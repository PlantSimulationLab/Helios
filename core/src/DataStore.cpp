/** \file "DataStore.cpp" Compact storage of the named data of primitives, objects and materials.

    Copyright (C) 2016-2026 Brian Bailey

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, version 2.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

*/

#include "DataStore.h"

#include <algorithm>
#include <mutex>
#include <new>

using namespace helios;

// ------ DataLabelRegistry -------- //

namespace {

    struct LabelRecord {
        std::string name;
        size_t hash = 0;
    };

    constexpr uint32_t LABEL_CHUNK_BITS = 10;
    constexpr uint32_t LABEL_CHUNK_SIZE = 1u << LABEL_CHUNK_BITS;
    constexpr uint32_t LABEL_MAX_CHUNKS = 1u << 14; // about 16 million labels

    //! Open-addressing hash table of label identifiers. A slot holds id+1, or 0 when empty. Once published a table is only added to; when it fills, a larger copy replaces it and the old one is kept.
    struct LabelTable {
        uint32_t mask;
        std::atomic<uint32_t> *slots;
    };

    struct LabelRegistryState {
        std::mutex mutex;
        std::atomic<LabelRecord *> chunks[LABEL_MAX_CHUNKS];
        std::atomic<uint32_t> count;
        std::atomic<LabelTable *> table;
        //! Tables replaced by larger ones, kept because a reader may still be probing one
        std::vector<LabelTable *> retired_tables;

        LabelRegistryState() : count(0), table(nullptr) {
            for (auto &chunk: chunks) {
                chunk.store(nullptr, std::memory_order_relaxed);
            }
        }
    };

    // Never destroyed, so data held by a Context with static storage duration can still be released at exit
    LabelRegistryState &labelRegistry() {
        static LabelRegistryState *state = new LabelRegistryState();
        return *state;
    }

    size_t hashLabel(std::string_view label) noexcept {
        return std::hash<std::string_view>{}(label);
    }

    const LabelRecord &labelRecord(const LabelRegistryState &state, uint32_t id) noexcept {
        return state.chunks[id >> LABEL_CHUNK_BITS].load(std::memory_order_acquire)[id & (LABEL_CHUNK_SIZE - 1)];
    }

    DataLabelID findInTable(const LabelRegistryState &state, const LabelTable *table, std::string_view label, size_t hash) noexcept {
        if (table == nullptr) {
            return INVALID_DATA_LABEL;
        }
        for (uint32_t i = uint32_t(hash) & table->mask;; i = (i + 1) & table->mask) {
            const uint32_t slot = table->slots[i].load(std::memory_order_acquire);
            if (slot == 0) {
                return INVALID_DATA_LABEL;
            }
            const LabelRecord &record = labelRecord(state, slot - 1);
            if (record.hash == hash && record.name == label) {
                return slot - 1;
            }
        }
    }

    void insertInTable(LabelTable *table, uint32_t id, size_t hash) noexcept {
        for (uint32_t i = uint32_t(hash) & table->mask;; i = (i + 1) & table->mask) {
            if (table->slots[i].load(std::memory_order_relaxed) == 0) {
                table->slots[i].store(id + 1, std::memory_order_release);
                return;
            }
        }
    }

} // namespace

DataLabelID DataLabelRegistry::find(std::string_view label) noexcept {
    const LabelRegistryState &state = labelRegistry();
    return findInTable(state, state.table.load(std::memory_order_acquire), label, hashLabel(label));
}

DataLabelID DataLabelRegistry::intern(std::string_view label) {
    LabelRegistryState &state = labelRegistry();
    const size_t hash = hashLabel(label);
    DataLabelID id = findInTable(state, state.table.load(std::memory_order_acquire), label, hash);
    if (id != INVALID_DATA_LABEL) {
        return id;
    }

    std::lock_guard<std::mutex> lock(state.mutex);
    LabelTable *table = state.table.load(std::memory_order_relaxed);
    id = findInTable(state, table, label, hash);
    if (id != INVALID_DATA_LABEL) {
        return id;
    }

    id = state.count.load(std::memory_order_relaxed);
    if ((id >> LABEL_CHUNK_BITS) >= LABEL_MAX_CHUNKS) {
        throw std::runtime_error("ERROR (DataLabelRegistry::intern): Too many distinct data labels have been created.");
    }
    LabelRecord *chunk = state.chunks[id >> LABEL_CHUNK_BITS].load(std::memory_order_relaxed);
    if (chunk == nullptr) {
        chunk = new LabelRecord[LABEL_CHUNK_SIZE];
        state.chunks[id >> LABEL_CHUNK_BITS].store(chunk, std::memory_order_release);
    }
    LabelRecord &record = chunk[id & (LABEL_CHUNK_SIZE - 1)];
    record.name.assign(label.data(), label.size());
    record.hash = hash;

    // Keep the table at most half full, so probes stay short. A full copy replaces it; readers still using the old one see every label that existed when they started.
    if (table == nullptr || 2 * (size_t(id) + 1) > size_t(table->mask) + 1) {
        const uint32_t capacity = table == nullptr ? 256u : 2u * (table->mask + 1);
        auto *grown = new LabelTable{capacity - 1, new std::atomic<uint32_t>[capacity]};
        for (uint32_t i = 0; i < capacity; i++) {
            grown->slots[i].store(0, std::memory_order_relaxed);
        }
        for (uint32_t existing = 0; existing < id; existing++) {
            insertInTable(grown, existing, labelRecord(state, existing).hash);
        }
        if (table != nullptr) {
            state.retired_tables.push_back(table);
        }
        table = grown;
        insertInTable(table, id, hash);
        state.table.store(table, std::memory_order_release);
    } else {
        insertInTable(table, id, hash);
    }
    state.count.store(id + 1, std::memory_order_release);
    return id;
}

const std::string &DataLabelRegistry::name(DataLabelID id) noexcept {
    return labelRecord(labelRegistry(), id).name;
}

uint32_t DataLabelRegistry::size() noexcept {
    return labelRegistry().count.load(std::memory_order_acquire);
}

// ------ Value blocks -------- //

size_t detail::dataTypeElementSize(HeliosDataType type) noexcept {
    switch (type) {
        case HELIOS_TYPE_INT:
        case HELIOS_TYPE_UINT:
        case HELIOS_TYPE_FLOAT:
            return 4;
        case HELIOS_TYPE_DOUBLE:
        case HELIOS_TYPE_VEC2:
        case HELIOS_TYPE_INT2:
            return 8;
        case HELIOS_TYPE_VEC3:
        case HELIOS_TYPE_INT3:
            return 12;
        case HELIOS_TYPE_VEC4:
        case HELIOS_TYPE_INT4:
            return 16;
        default:
            return 0;
    }
}

const char *detail::dataTypeName(HeliosDataType type) noexcept {
    switch (type) {
        case HELIOS_TYPE_INT:
            return "int";
        case HELIOS_TYPE_UINT:
            return "uint";
        case HELIOS_TYPE_FLOAT:
            return "float";
        case HELIOS_TYPE_DOUBLE:
            return "double";
        case HELIOS_TYPE_VEC2:
            return "vec2";
        case HELIOS_TYPE_VEC3:
            return "vec3";
        case HELIOS_TYPE_VEC4:
            return "vec4";
        case HELIOS_TYPE_INT2:
            return "int2";
        case HELIOS_TYPE_INT3:
            return "int3";
        case HELIOS_TYPE_INT4:
            return "int4";
        case HELIOS_TYPE_STRING:
            return "string";
        case HELIOS_TYPE_BOOL:
            return "bool";
        default:
            return "unknown";
    }
}

namespace {

    detail::ValueBlock *allocateBlock(uint32_t count, size_t payload_bytes) {
        void *memory = ::operator new(8 + payload_bytes);
        auto *block = static_cast<detail::ValueBlock *>(memory);
        new (&block->refs) std::atomic<uint32_t>(1);
        block->count = count;
        return block;
    }

    void releaseBlock(detail::ValueBlock *block) noexcept {
        if (block->refs.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            ::operator delete(block);
        }
    }

    void retainBlock(detail::ValueBlock *block) noexcept {
        block->refs.fetch_add(1, std::memory_order_relaxed);
    }

    size_t blockBytes(const DataEntry &entry) noexcept {
        const detail::ValueBlock *block = entry.block;
        if (entry.type == HELIOS_TYPE_STRING) {
            const auto *offsets = reinterpret_cast<const uint32_t *>(block->payload());
            return 8 + 4 * (size_t(block->count) + 1) + offsets[block->count];
        }
        return 8 + size_t(block->count) * detail::dataTypeElementSize(HeliosDataType(entry.type));
    }

    detail::ValueBlock *makeStringBlock(const std::string_view *values, uint32_t count) {
        size_t characters = 0;
        for (uint32_t i = 0; i < count; i++) {
            characters += values[i].size();
        }
        detail::ValueBlock *block = allocateBlock(count, 4 * (size_t(count) + 1) + characters);
        auto *offsets = reinterpret_cast<uint32_t *>(block->payload());
        char *chars = reinterpret_cast<char *>(block->payload() + 4 * (size_t(count) + 1));
        uint32_t offset = 0;
        for (uint32_t i = 0; i < count; i++) {
            offsets[i] = offset;
            if (!values[i].empty()) {
                std::memcpy(chars + offset, values[i].data(), values[i].size());
            }
            offset += uint32_t(values[i].size());
        }
        offsets[count] = offset;
        return block;
    }

    std::string_view singleString(const detail::ValueBlock *block) noexcept {
        const auto *offsets = reinterpret_cast<const uint32_t *>(block->payload());
        const char *chars = reinterpret_cast<const char *>(block->payload() + 8);
        return {chars, offsets[1]};
    }

    //! Recently made blocks of single long strings, so that a string set on many primitives one at a time (or from the threads of a parallel loop) is stored once per thread rather than once per primitive
    struct SharedStringCache {
        static constexpr uint32_t SLOTS = 16;
        detail::ValueBlock *blocks[SLOTS] = {};
        size_t hashes[SLOTS] = {};

        ~SharedStringCache() {
            for (auto *block: blocks) {
                if (block != nullptr) {
                    releaseBlock(block);
                }
            }
        }

        //! A block holding the string, with a reference taken for the caller
        detail::ValueBlock *acquire(std::string_view value) {
            const size_t hash = std::hash<std::string_view>{}(value);
            const uint32_t slot = uint32_t(hash) & (SLOTS - 1);
            detail::ValueBlock *cached = blocks[slot];
            if (cached != nullptr && hashes[slot] == hash && singleString(cached) == value) {
                retainBlock(cached);
                return cached;
            }
            detail::ValueBlock *block = makeStringBlock(&value, 1);
            if (cached != nullptr) {
                releaseBlock(cached);
            }
            retainBlock(block); // the cache's reference
            blocks[slot] = block;
            hashes[slot] = hash;
            return block;
        }
    };

    thread_local SharedStringCache shared_string_cache;

    void releaseValue(DataEntry &entry) noexcept {
        if (entry.kind == DataEntry::KIND_BLOCK) {
            releaseBlock(entry.block);
        }
        entry.kind = DataEntry::KIND_EMPTY;
        entry.block = nullptr;
    }

    uint32_t grownCapacity(uint32_t capacity) noexcept {
        return capacity < 4 ? capacity + 1 : capacity + capacity / 2;
    }

} // namespace

// ------ DataStore -------- //

DataStore::DataStore(const DataStore &other) {
    if (other.empty()) {
        return;
    }
    const uint32_t count = other.block_->count;
    block_ = static_cast<Header *>(::operator new(sizeof(Header) + size_t(count) * sizeof(DataEntry)));
    block_->count = count;
    block_->capacity = count;
    std::memcpy(static_cast<void *>(block_->entries()), other.block_->entries(), size_t(count) * sizeof(DataEntry));
    DataEntry *entries = block_->entries();
    for (uint32_t i = 0; i < count; i++) {
        if (entries[i].kind == DataEntry::KIND_BLOCK) {
            retainBlock(entries[i].block);
        }
    }
}

DataStore &DataStore::operator=(const DataStore &other) {
    if (this != &other) {
        DataStore copy(other);
        std::swap(block_, copy.block_);
    }
    return *this;
}

DataStore &DataStore::operator=(DataStore &&other) noexcept {
    if (this != &other) {
        clear();
        block_ = other.block_;
        other.block_ = nullptr;
    }
    return *this;
}

DataStore::~DataStore() {
    clear();
}

void DataStore::clear() noexcept {
    if (block_ == nullptr) {
        return;
    }
    DataEntry *entries = block_->entries();
    for (uint32_t i = 0; i < block_->count; i++) {
        releaseValue(entries[i]);
    }
    ::operator delete(block_);
    block_ = nullptr;
}

const DataEntry *DataStore::findEntry(DataLabelID label) const noexcept {
    if (block_ == nullptr) {
        return nullptr;
    }
    const DataEntry *entries = block_->entries();
    const uint32_t count = block_->count;
    if (count <= 8) {
        for (uint32_t i = 0; i < count; i++) {
            if (entries[i].label == label) {
                return &entries[i];
            }
        }
        return nullptr;
    }
    const DataEntry *found = std::lower_bound(entries, entries + count, label, [](const DataEntry &entry, DataLabelID value) { return entry.label < value; });
    return found != entries + count && found->label == label ? found : nullptr;
}

DataEntry &DataStore::prepareEntry(DataLabelID label, HeliosDataType type) {
    if (DataEntry *existing = const_cast<DataEntry *>(findEntry(label))) {
        releaseValue(*existing);
        existing->type = uint8_t(type);
        return *existing;
    }

    const uint32_t count = block_ == nullptr ? 0u : block_->count;
    const uint32_t capacity = block_ == nullptr ? 0u : block_->capacity;
    if (count == capacity) {
        const uint32_t new_capacity = grownCapacity(capacity);
        auto *grown = static_cast<Header *>(::operator new(sizeof(Header) + size_t(new_capacity) * sizeof(DataEntry)));
        grown->count = count;
        grown->capacity = new_capacity;
        if (block_ != nullptr) {
            std::memcpy(static_cast<void *>(grown->entries()), block_->entries(), size_t(count) * sizeof(DataEntry));
            ::operator delete(block_);
        }
        block_ = grown;
    }

    DataEntry *entries = block_->entries();
    DataEntry *position = std::lower_bound(entries, entries + count, label, [](const DataEntry &entry, DataLabelID value) { return entry.label < value; });
    const size_t index = size_t(position - entries);
    if (index < count) {
        std::memmove(static_cast<void *>(position + 1), position, (count - index) * sizeof(DataEntry));
    }
    position->label = label;
    position->type = uint8_t(type);
    position->kind = DataEntry::KIND_EMPTY;
    position->reserved = 0;
    position->block = nullptr;
    block_->count = count + 1;
    return *position;
}

void DataStore::setNumericArray(DataLabelID label, HeliosDataType type, const void *values, uint32_t count, size_t element_size) {
    if (count == 1) {
        DataEntry &entry = prepareEntry(label, type);
        entry.kind = DataEntry::KIND_INLINE;
        std::memcpy(entry.inline_bytes, values, element_size);
        return;
    }
    if (count == 0) {
        prepareEntry(label, type);
        return;
    }
    detail::ValueBlock *block = allocateBlock(count, size_t(count) * element_size);
    std::memcpy(block->payload(), values, size_t(count) * element_size);
    DataEntry &entry = prepareEntry(label, type);
    entry.kind = DataEntry::KIND_BLOCK;
    entry.block = block;
}

void DataStore::setString(DataLabelID label, std::string_view value) {
    if (value.size() <= 15) {
        DataEntry &entry = prepareEntry(label, HELIOS_TYPE_STRING);
        entry.kind = DataEntry::KIND_SHORT_STRING;
        std::memset(entry.inline_bytes, 0, sizeof(entry.inline_bytes));
        if (!value.empty()) {
            std::memcpy(entry.inline_bytes, value.data(), value.size());
        }
        entry.inline_bytes[15] = uint8_t(value.size());
        return;
    }
    detail::ValueBlock *block = shared_string_cache.acquire(value);
    DataEntry &entry = prepareEntry(label, HELIOS_TYPE_STRING);
    entry.kind = DataEntry::KIND_BLOCK;
    entry.block = block;
}

void DataStore::setStrings(DataLabelID label, const std::vector<std::string_view> &values) {
    if (values.size() == 1) {
        setString(label, values.front());
        return;
    }
    if (values.empty()) {
        prepareEntry(label, HELIOS_TYPE_STRING);
        return;
    }
    detail::ValueBlock *block = makeStringBlock(values.data(), uint32_t(values.size()));
    DataEntry &entry = prepareEntry(label, HELIOS_TYPE_STRING);
    entry.kind = DataEntry::KIND_BLOCK;
    entry.block = block;
}

std::string_view DataStore::stringAt(const DataEntry &entry, uint32_t i) noexcept {
    if (entry.kind == DataEntry::KIND_SHORT_STRING) {
        return {reinterpret_cast<const char *>(entry.inline_bytes), entry.inline_bytes[15]};
    }
    const detail::ValueBlock *block = entry.block;
    const auto *offsets = reinterpret_cast<const uint32_t *>(block->payload());
    const char *chars = reinterpret_cast<const char *>(block->payload() + 4 * (size_t(block->count) + 1));
    return {chars + offsets[i], size_t(offsets[i + 1] - offsets[i])};
}

void DataStore::makeBlockUnique(DataEntry &entry) {
    detail::ValueBlock *block = entry.block;
    if (block->refs.load(std::memory_order_acquire) == 1) {
        return;
    }
    const size_t bytes = blockBytes(entry);
    detail::ValueBlock *copy = allocateBlock(block->count, bytes - 8);
    std::memcpy(copy->payload(), block->payload(), bytes - 8);
    entry.block = copy;
    releaseBlock(block);
}

bool DataStore::erase(DataLabelID label) {
    DataEntry *entry = const_cast<DataEntry *>(findEntry(label));
    if (entry == nullptr) {
        return false;
    }
    releaseValue(*entry);
    DataEntry *entries = block_->entries();
    const size_t index = size_t(entry - entries);
    const uint32_t count = block_->count;
    if (index + 1 < count) {
        std::memmove(static_cast<void *>(entry), entry + 1, (count - index - 1) * sizeof(DataEntry));
    }
    block_->count = count - 1;
    if (block_->count == 0) {
        ::operator delete(block_);
        block_ = nullptr;
    }
    return true;
}

bool DataStore::duplicate(DataLabelID from, DataLabelID to) {
    const DataEntry *source = findEntry(from);
    if (source == nullptr) {
        return false;
    }
    if (from == to) {
        return true;
    }
    // Copied first: inserting 'to' can move the entries
    DataEntry value = *source;
    if (value.kind == DataEntry::KIND_BLOCK) {
        retainBlock(value.block);
    }
    DataEntry &entry = prepareEntry(to, HeliosDataType(value.type));
    entry.kind = value.kind;
    std::memcpy(entry.inline_bytes, value.inline_bytes, sizeof(entry.inline_bytes));
    return true;
}

std::vector<std::string> DataStore::sortedLabels() const {
    std::vector<std::string> labels;
    labels.reserve(labelCount());
    forEach([&](DataLabelID label, HeliosDataType) { labels.push_back(DataLabelRegistry::name(label)); });
    std::sort(labels.begin(), labels.end());
    return labels;
}

bool DataStore::operator==(const DataStore &other) const noexcept {
    if (block_ == other.block_) {
        return true;
    }
    const uint32_t count = labelCount();
    if (count != other.labelCount()) {
        return false;
    }
    if (count == 0) {
        return true;
    }
    // Entries are sorted by label, so equal stores have equal entries at each position
    const DataEntry *entries = block_->entries();
    const DataEntry *other_entries = other.block_->entries();
    for (uint32_t i = 0; i < count; i++) {
        const DataEntry &a = entries[i];
        const DataEntry &b = other_entries[i];
        if (a.label != b.label || a.type != b.type || a.kind != b.kind) {
            return false;
        }
        switch (a.kind) {
            case DataEntry::KIND_INLINE:
                if (std::memcmp(a.inline_bytes, b.inline_bytes, detail::dataTypeElementSize(HeliosDataType(a.type))) != 0) {
                    return false;
                }
                break;
            case DataEntry::KIND_SHORT_STRING:
                // Short strings are zero-filled past their characters
                if (std::memcmp(a.inline_bytes, b.inline_bytes, sizeof(a.inline_bytes)) != 0) {
                    return false;
                }
                break;
            case DataEntry::KIND_BLOCK: {
                if (a.block == b.block) {
                    break;
                }
                const size_t bytes = blockBytes(a);
                if (bytes != blockBytes(b) || a.block->count != b.block->count || std::memcmp(a.block->payload(), b.block->payload(), bytes - 8) != 0) {
                    return false;
                }
                break;
            }
            default:
                break;
        }
    }
    return true;
}

size_t DataStore::heapBytes() const noexcept {
    if (block_ == nullptr) {
        return 0;
    }
    size_t bytes = sizeof(Header) + size_t(block_->capacity) * sizeof(DataEntry);
    const DataEntry *entries = block_->entries();
    for (uint32_t i = 0; i < block_->count; i++) {
        if (entries[i].kind == DataEntry::KIND_BLOCK) {
            bytes += blockBytes(entries[i]);
        }
    }
    return bytes;
}
