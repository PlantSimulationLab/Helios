/** \file "PathTracerVulkanScene.h" The path tracer's scene on the Vulkan device: acceleration structure and shading data (internal header).

    Copyright (C) 2016-2026 Brian Bailey

    This library is free software; you can redistribute it and/or
    modify it under the terms of the GNU Lesser General Public
    License as published by the Free Software Foundation; either
    version 2.1 of the License, or (at your option) any later version.

    This library is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
    Lesser General Public License for more details.

    SPDX-License-Identifier: LGPL-2.1-or-later

*/

#ifndef HELIOS_VISUALIZER_PATHTRACERVULKANSCENE_H
#define HELIOS_VISUALIZER_PATHTRACERVULKANSCENE_H

#include "../PathTracerScene.h"
#include "PathTracerVulkan.h"

namespace helios::pathtracer_gpu {

    //! Scene data on the device, in the layout of shaders/common/traversal.glsl (bindings 0 to 5) and shaders/common/scene.glsl (6 to 11)
    /**
     * Primitive index i in the shaders is record i of the scene data. update() uploads only what changed: the BVH and leaf records when the
     * geometry generation or the order of the records changed, the textures, normal maps and masks when their tables changed, and the
     * records, texture coordinates and materials (which carry the appearance) every time.
     */
    class VulkanScene {
    public:
        //! Number of traversal bindings (0 to TRAVERSAL_BINDING_COUNT - 1)
        static constexpr uint32_t TRAVERSAL_BINDING_COUNT = 6;
        //! Number of shading bindings, which follow the traversal bindings
        static constexpr uint32_t SHADING_BINDING_COUNT = 6;

        explicit VulkanScene(std::shared_ptr<VulkanDevice> device);

        //! Upload scene data (see the class description for what is uploaded)
        /**
         * \note An error is raised if the scene data refers outside its arrays, or does not fit in the device's storage buffers.
         */
        void update(const PathTracerSceneData &data);

        //! Whether the scene has no primitives (nothing can be traced, and no buffers are bound)
        [[nodiscard]] bool empty() const {
            return record_count == 0;
        }

        //! Number of primitives
        [[nodiscard]] size_t primitiveCount() const {
            return record_count;
        }

        //! The traversal buffers, in binding order
        [[nodiscard]] std::vector<const VulkanBuffer *> traversalBindings() const;

        //! The traversal buffers followed by the shading buffers, in binding order
        [[nodiscard]] std::vector<const VulkanBuffer *> allBindings() const;

    private:
        std::shared_ptr<VulkanDevice> device;
        // Traversal: compressed BVH nodes, leaf records, scene records, texture coordinates, mask bits, mask information
        VulkanBuffer nodes, leaf_records, records, uvs, mask_bits, mask_info;
        // Shading: vertices, texture texels, texture information, normal-map texels, normal-map information, materials
        VulkanBuffer vertices, texture_texels, texture_info, normal_texels, normal_info, materials;

        size_t record_count = 0;
        bool geometry_uploaded = false;
        uint64_t uploaded_generation = 0;
        //! UUIDs of the records the BVH was built for, in record order (a new order needs a new BVH, whose leaves index records)
        std::vector<uint32_t> uploaded_record_UUIDs;
        // The image tables uploaded, held so that an image cannot be freed and another allocated at its address, which a comparison of
        // addresses would take for the same image
        std::vector<std::shared_ptr<const PathTracerSceneTexture>> uploaded_textures;
        std::vector<std::shared_ptr<const NormalMapTexels>> uploaded_normal_maps;
        std::vector<std::shared_ptr<const PathTracerSceneMask>> uploaded_masks;
        bool images_uploaded = false;
    };

} // namespace helios::pathtracer_gpu

#endif
