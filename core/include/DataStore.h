/**
 * \file "DataStore.h" Compact storage of the named data of primitives, objects and materials.
 *
 * Copyright (C) 2016-2026 Brian Bailey
 *
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * This library is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#ifndef HELIOS_DATASTORE
#define HELIOS_DATASTORE

#include <atomic>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "helios_vector_types.h"

namespace helios {

    //! Data types
    enum HeliosDataType {
        //! integer data type
        HELIOS_TYPE_INT = 0,
        //! unsigned integer data type
        HELIOS_TYPE_UINT = 1,
        //! floating point data type
        HELIOS_TYPE_FLOAT = 2,
        //! double data type
        HELIOS_TYPE_DOUBLE = 3,
        //! helios::vec2 data type
        HELIOS_TYPE_VEC2 = 4,
        //! helios::vec3 data type
        HELIOS_TYPE_VEC3 = 5,
        //! helios::vec4 data type
        HELIOS_TYPE_VEC4 = 6,
        //! helios::int2 data type
        HELIOS_TYPE_INT2 = 7,
        //! helios::int3 data type
        HELIOS_TYPE_INT3 = 8,
        //! helios::int4 data type
        HELIOS_TYPE_INT4 = 9,
        //! std::string data type
        HELIOS_TYPE_STRING = 10,
        //! bool data type
        HELIOS_TYPE_BOOL = 11,
        //! unknown/uninitialized data type (used for registry queries)
        HELIOS_TYPE_UNKNOWN = 12,
    };

    //! Identifier of a data label, interned by DataLabelRegistry
    using DataLabelID = uint32_t;

    //! DataLabelID of a label that has never been interned
    inline constexpr DataLabelID INVALID_DATA_LABEL = 0xFFFFFFFFu;

    //! Process-wide table of the labels of primitive, object and material data
    /**
     * A label is interned once and then referred to by a small integer, so a primitive's data hold no copy of their labels. Every Context uses the same table, so a label has the same identifier in all of
     * them; what each Context records about a label (its type, how many primitives hold it) is kept by that Context. Interned labels are never freed, so code should not build an unbounded number of
     * distinct labels (one per primitive, say).
     *
     * find() takes no lock and never allocates, so concurrent reads of data do not contend. intern() is thread-safe.
     * \note A program that links the Helios core into more than one shared library gets one table per library, and data must not be passed between them.
     */
    class DataLabelRegistry {
    public:
        //! Identifier of a label, interning it if it is new
        static DataLabelID intern(std::string_view label);
        //! Identifier of a label, or INVALID_DATA_LABEL if it has never been interned. Lock-free.
        [[nodiscard]] static DataLabelID find(std::string_view label) noexcept;
        //! The label with an identifier returned by intern(). The reference stays valid for the life of the program.
        [[nodiscard]] static const std::string &name(DataLabelID id) noexcept;
        //! Number of labels interned so far
        [[nodiscard]] static uint32_t size() noexcept;
    };

    namespace detail {

        //! Shared, immutable values of an entry that do not fit inline: an array, or a string longer than 15 characters
        /**
         * The values follow this 8-byte header. A string block holds count+1 uint32 offsets and then the characters. Blocks are reference counted, so copies of a store share them; a block is never
         * changed while shared (see DataStore::mutableValues()).
         */
        struct ValueBlock {
            std::atomic<uint32_t> refs;
            uint32_t count;

            [[nodiscard]] unsigned char *payload() noexcept {
                return reinterpret_cast<unsigned char *>(this) + 8;
            }
            [[nodiscard]] const unsigned char *payload() const noexcept {
                return reinterpret_cast<const unsigned char *>(this) + 8;
            }
        };

        //! Type traits of the value types a DataStore holds
        template<typename T>
        struct DataTypeOf;
        template<>
        struct DataTypeOf<int> {
            static constexpr HeliosDataType value = HELIOS_TYPE_INT;
        };
        template<>
        struct DataTypeOf<uint> {
            static constexpr HeliosDataType value = HELIOS_TYPE_UINT;
        };
        template<>
        struct DataTypeOf<float> {
            static constexpr HeliosDataType value = HELIOS_TYPE_FLOAT;
        };
        template<>
        struct DataTypeOf<double> {
            static constexpr HeliosDataType value = HELIOS_TYPE_DOUBLE;
        };
        template<>
        struct DataTypeOf<vec2> {
            static constexpr HeliosDataType value = HELIOS_TYPE_VEC2;
        };
        template<>
        struct DataTypeOf<vec3> {
            static constexpr HeliosDataType value = HELIOS_TYPE_VEC3;
        };
        template<>
        struct DataTypeOf<vec4> {
            static constexpr HeliosDataType value = HELIOS_TYPE_VEC4;
        };
        template<>
        struct DataTypeOf<int2> {
            static constexpr HeliosDataType value = HELIOS_TYPE_INT2;
        };
        template<>
        struct DataTypeOf<int3> {
            static constexpr HeliosDataType value = HELIOS_TYPE_INT3;
        };
        template<>
        struct DataTypeOf<int4> {
            static constexpr HeliosDataType value = HELIOS_TYPE_INT4;
        };
        template<>
        struct DataTypeOf<std::string> {
            static constexpr HeliosDataType value = HELIOS_TYPE_STRING;
        };

        //! Whether T is one of the numeric value types a DataStore holds (every type but std::string)
        template<typename T>
        inline constexpr bool is_numeric_data_v = std::is_same_v<T, int> || std::is_same_v<T, uint> || std::is_same_v<T, float> || std::is_same_v<T, double> || std::is_same_v<T, vec2> || std::is_same_v<T, vec3> || std::is_same_v<T, vec4> ||
                                                  std::is_same_v<T, int2> || std::is_same_v<T, int3> || std::is_same_v<T, int4>;

        //! Whether T is a string type a DataStore accepts (std::string or a C string)
        template<typename T>
        inline constexpr bool is_string_data_v = std::is_same_v<T, std::string> || std::is_same_v<std::decay_t<T>, const char *> || std::is_same_v<std::decay_t<T>, char *>;

        //! Size in bytes of one value of a numeric data type (0 for strings and unknown types)
        [[nodiscard]] size_t dataTypeElementSize(HeliosDataType type) noexcept;

        //! Name of a data type as used in error messages ("int", "vec3", "string", ...)
        [[nodiscard]] const char *dataTypeName(HeliosDataType type) noexcept;

        //! Name of the data type of T as used in error messages
        template<typename T>
        [[nodiscard]] const char *dataTypeNameOf() noexcept {
            if constexpr (is_string_data_v<T>) {
                return "string";
            } else {
                return dataTypeName(DataTypeOf<T>::value);
            }
        }

    } // namespace detail

    //! One labelled value or array of a DataStore
    struct DataEntry {
        //! How the value is held
        enum Kind : uint8_t {
            //! An empty array
            KIND_EMPTY = 0,
            //! One numeric value, in inline_bytes
            KIND_INLINE = 1,
            //! One string of up to 15 characters, in inline_bytes, with its length in inline_bytes[15]
            KIND_SHORT_STRING = 2,
            //! An array, or a longer string, in a shared ValueBlock
            KIND_BLOCK = 3
        };

        DataLabelID label;
        uint8_t type; // HeliosDataType
        uint8_t kind; // Kind
        uint16_t reserved;
        union {
            alignas(8) unsigned char inline_bytes[16];
            detail::ValueBlock *block;
        };

        //! Number of values held
        [[nodiscard]] uint32_t count() const noexcept {
            switch (kind) {
                case KIND_EMPTY:
                    return 0;
                case KIND_INLINE:
                case KIND_SHORT_STRING:
                    return 1;
                default:
                    return block->count;
            }
        }
    };

    //! Compact storage of the named data of one primitive, object or material
    /**
     * An empty store is a single null pointer. Its entries are kept in one allocation, sorted by label identifier. A numeric value or a string of up to 15 characters is held in its entry; an array or a
     * longer string is held in a shared, reference-counted block, so copying a store (as when copying a primitive) shares its arrays and strings rather than duplicating them. Equal long strings set
     * one after another are also shared.
     *
     * Concurrent const access is safe. Changing one store while another thread reads or changes the same store is not, but stores that share blocks may be changed from different threads.
     */
    class DataStore {
    public:
        //! Result of a get
        enum class Status : uint8_t {
            //! The value was read
            OK,
            //! No entry has the label
            MISSING,
            //! The entry holds another type
            TYPE_MISMATCH,
            //! A scalar was requested from an entry holding an empty array
            EMPTY
        };

        DataStore() noexcept = default;
        DataStore(const DataStore &other);
        DataStore(DataStore &&other) noexcept : block_(other.block_) {
            other.block_ = nullptr;
        }
        DataStore &operator=(const DataStore &other);
        DataStore &operator=(DataStore &&other) noexcept;
        ~DataStore();

        //! Whether the store holds no entries
        [[nodiscard]] bool empty() const noexcept {
            return block_ == nullptr || block_->count == 0;
        }

        //! Number of entries
        [[nodiscard]] uint32_t labelCount() const noexcept {
            return block_ == nullptr ? 0u : block_->count;
        }

        //! Whether an entry has the label
        [[nodiscard]] bool exists(DataLabelID label) const noexcept {
            return findEntry(label) != nullptr;
        }

        //! Type of the entry with the label, or HELIOS_TYPE_UNKNOWN if there is none
        [[nodiscard]] HeliosDataType type(DataLabelID label) const noexcept {
            const DataEntry *entry = findEntry(label);
            return entry == nullptr ? HELIOS_TYPE_UNKNOWN : HeliosDataType(entry->type);
        }

        //! Number of values of the entry with the label, or 0 if there is none
        [[nodiscard]] uint32_t size(DataLabelID label) const noexcept {
            const DataEntry *entry = findEntry(label);
            return entry == nullptr ? 0u : entry->count();
        }

        //! The entry with the label, or nullptr
        [[nodiscard]] const DataEntry *findEntry(DataLabelID label) const noexcept;

        //! Set a scalar value, replacing any entry with the label
        template<typename T>
        void set(DataLabelID label, const T &value) {
            if constexpr (detail::is_string_data_v<T>) {
                setString(label, std::string_view(value));
            } else {
                static_assert(detail::is_numeric_data_v<T>, "DataStore::set() was called with an unsupported type.");
                static_assert(sizeof(T) <= 16 && std::is_trivially_copyable_v<T>);
                DataEntry &entry = prepareEntry(label, detail::DataTypeOf<T>::value);
                entry.kind = DataEntry::KIND_INLINE;
                std::memcpy(entry.inline_bytes, &value, sizeof(T));
            }
        }

        //! Set an array of values, replacing any entry with the label
        template<typename T>
        void set(DataLabelID label, const std::vector<T> &values) {
            if constexpr (detail::is_string_data_v<T>) {
                std::vector<std::string_view> views;
                views.reserve(values.size());
                for (const auto &value: values) {
                    views.emplace_back(value);
                }
                setStrings(label, views);
            } else {
                static_assert(detail::is_numeric_data_v<T>, "DataStore::set() was called with an unsupported type.");
                setNumericArray(label, detail::DataTypeOf<T>::value, values.data(), uint32_t(values.size()), sizeof(T));
            }
        }

        //! Set one string, replacing any entry with the label
        void setString(DataLabelID label, std::string_view value);

        //! Set an array of strings, replacing any entry with the label
        void setStrings(DataLabelID label, const std::vector<std::string_view> &values);

        //! Read a scalar value (the first value of an array)
        template<typename T>
        Status get(DataLabelID label, T &value) const {
            const DataEntry *entry = findEntry(label);
            if (entry == nullptr) {
                return Status::MISSING;
            }
            if constexpr (detail::is_string_data_v<T>) {
                if (entry->type != HELIOS_TYPE_STRING) {
                    return Status::TYPE_MISMATCH;
                }
                if constexpr (std::is_same_v<T, std::string>) {
                    if (entry->count() == 0) {
                        return Status::EMPTY;
                    }
                    const std::string_view view = stringAt(*entry, 0);
                    value.assign(view.data(), view.size());
                } else {
                    static_assert(std::is_same_v<T, std::string>, "DataStore::get() cannot return a string as a C string; read it into a std::string.");
                }
            } else {
                static_assert(detail::is_numeric_data_v<T>, "DataStore::get() was called with an unsupported type.");
                if (entry->type != detail::DataTypeOf<T>::value) {
                    return Status::TYPE_MISMATCH;
                }
                if (entry->kind == DataEntry::KIND_INLINE) {
                    std::memcpy(&value, entry->inline_bytes, sizeof(T));
                } else if (entry->kind == DataEntry::KIND_BLOCK && entry->block->count > 0) {
                    std::memcpy(&value, entry->block->payload(), sizeof(T));
                } else {
                    return Status::EMPTY;
                }
            }
            return Status::OK;
        }

        //! Read all values of an entry
        template<typename T>
        Status get(DataLabelID label, std::vector<T> &values) const {
            const DataEntry *entry = findEntry(label);
            if (entry == nullptr) {
                return Status::MISSING;
            }
            if constexpr (std::is_same_v<T, std::string>) {
                if (entry->type != HELIOS_TYPE_STRING) {
                    return Status::TYPE_MISMATCH;
                }
                const uint32_t count = entry->count();
                values.resize(count);
                for (uint32_t i = 0; i < count; i++) {
                    const std::string_view view = stringAt(*entry, i);
                    values[i].assign(view.data(), view.size());
                }
            } else {
                static_assert(detail::is_numeric_data_v<T>, "DataStore::get() was called with an unsupported type.");
                if (entry->type != detail::DataTypeOf<T>::value) {
                    return Status::TYPE_MISMATCH;
                }
                if (entry->kind == DataEntry::KIND_INLINE) {
                    values.resize(1);
                    std::memcpy(values.data(), entry->inline_bytes, sizeof(T));
                } else if (entry->kind == DataEntry::KIND_BLOCK) {
                    values.resize(entry->block->count);
                    if (!values.empty()) {
                        std::memcpy(values.data(), entry->block->payload(), sizeof(T) * values.size());
                    }
                } else {
                    values.clear();
                }
            }
            return Status::OK;
        }

        //! Writable access to the values of a numeric entry, for changing them in place
        /**
         * A block shared with other stores is copied first, so the change does not reach them.
         * \param[in] label Label of the entry
         * \param[out] count Number of values
         * \return Pointer to the first value, or nullptr if there is no entry with the label or it holds another type
         */
        template<typename T>
        T *mutableValues(DataLabelID label, uint32_t &count) {
            static_assert(detail::is_numeric_data_v<T>, "DataStore::mutableValues() is only for numeric data.");
            count = 0;
            DataEntry *entry = const_cast<DataEntry *>(findEntry(label));
            if (entry == nullptr || entry->type != detail::DataTypeOf<T>::value) {
                return nullptr;
            }
            if (entry->kind == DataEntry::KIND_INLINE) {
                count = 1;
                return reinterpret_cast<T *>(entry->inline_bytes);
            }
            if (entry->kind == DataEntry::KIND_EMPTY) {
                return nullptr;
            }
            makeBlockUnique(*entry);
            count = entry->block->count;
            return reinterpret_cast<T *>(entry->block->payload());
        }

        //! Remove the entry with the label
        /**
         * \return True if there was one
         */
        bool erase(DataLabelID label);

        //! Make the entry 'to' a copy of the entry 'from' (sharing its block)
        /**
         * \return False if there is no entry 'from'
         */
        bool duplicate(DataLabelID from, DataLabelID to);

        //! Remove every entry
        void clear() noexcept;

        //! The labels of all entries, sorted alphabetically
        [[nodiscard]] std::vector<std::string> sortedLabels() const;

        //! Call f(label, type) for every entry, in order of label identifier
        template<typename F>
        void forEach(F &&f) const {
            if (block_ == nullptr) {
                return;
            }
            const DataEntry *entries = block_->entries();
            for (uint32_t i = 0; i < block_->count; i++) {
                f(entries[i].label, HeliosDataType(entries[i].type));
            }
        }

        //! The i-th string of a string entry
        [[nodiscard]] static std::string_view stringAt(const DataEntry &entry, uint32_t i) noexcept;

        //! Heap memory held by this store, counting a shared block in full (for tests and diagnostics)
        [[nodiscard]] size_t heapBytes() const noexcept;

        //! Whether two stores hold the same labels with the same types and values
        [[nodiscard]] bool operator==(const DataStore &other) const noexcept;

        //! Whether two stores differ in a label, a type or a value
        [[nodiscard]] bool operator!=(const DataStore &other) const noexcept {
            return !(*this == other);
        }

    private:
        struct Header {
            uint32_t count;
            uint32_t capacity;

            [[nodiscard]] DataEntry *entries() noexcept {
                return reinterpret_cast<DataEntry *>(this + 1);
            }
            [[nodiscard]] const DataEntry *entries() const noexcept {
                return reinterpret_cast<const DataEntry *>(this + 1);
            }
        };
        static_assert(sizeof(Header) == 8);

        Header *block_ = nullptr;

        //! The entry with the label, inserted if there is none and emptied of its old value if there is, with its type set
        DataEntry &prepareEntry(DataLabelID label, HeliosDataType type);
        void setNumericArray(DataLabelID label, HeliosDataType type, const void *values, uint32_t count, size_t element_size);
        static void makeBlockUnique(DataEntry &entry);
    };

    static_assert(sizeof(DataEntry) == 24, "DataEntry is expected to be 24 bytes");
    static_assert(sizeof(DataStore) == sizeof(void *), "DataStore is expected to be a single pointer");

} // namespace helios

#endif
