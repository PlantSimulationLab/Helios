/** \file "VisualizerCore.cpp" Visualizer core functions including constructors, initialization, and utility functions.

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

// OpenGL Includes
#include <GL/glew.h>
#include <GLFW/glfw3.h>

// Freetype Libraries (rendering fonts)
extern "C" {
#include <ft2build.h>
#include FT_FREETYPE_H
}

#include "Visualizer.h"
#include "PathTracerCache.h"
#include "VisualizerMacOS.h"

#include "json.hpp"

#ifdef HELIOS_VISUALIZER_EGL
// eglplatform.h selects its native types from the platform it thinks is in use, and defaults
// to X11 on Linux, pulling in Xlib.h. Xlib declares `typedef XID Colormap` at global scope,
// which collides with the global `struct Colormap` declared in Visualizer.h; the two cannot
// coexist in either include order. This context is always created through
// EGL_PLATFORM_DEVICE_EXT with pbuffer surfaces and never touches an X11 display, window or
// visual, so the X11 platform headers are not needed here. EGL_NO_X11 is the current spelling
// and MESA_EGL_NO_X11_HEADERS the older Mesa one; both are defined for compatibility.
#ifndef EGL_NO_X11
#define EGL_NO_X11
#endif
#ifndef MESA_EGL_NO_X11_HEADERS
#define MESA_EGL_NO_X11_HEADERS
#endif
#include <EGL/egl.h>
#include <EGL/eglext.h>
#endif


using namespace helios;

// Reference counter for GLFW initialization
// GLFW should be initialized once and kept alive for the entire application lifetime
// This avoids macOS-specific issues with reinitializing GLFW after termination
static int glfw_reference_count = 0;

// Number of Visualizers with a GLFW window that can be shown (not headless). On macOS a headless Visualizer makes the process a background application, with no Dock icon, only while there are none.
static int glfw_windowed_visualizer_count = 0;

// Number of Visualizers rendering through each EGL display. eglGetPlatformDisplayEXT returns the same display for the same device to
// every caller, and eglTerminate is not reference counted, so a display is terminated only when no Visualizer uses it.
static std::map<void *, int> egl_display_reference_count;

int read_JPEG_file(const char *filename, std::vector<unsigned char> &texture, uint &height, uint &width) {
    std::vector<helios::RGBcolor> rgb_data;
    helios::readJPEG(filename, width, height, rgb_data);

    texture.clear();
    texture.reserve(width * height * 4);

    for (const auto &pixel: rgb_data) {
        texture.push_back(static_cast<unsigned char>(pixel.r * 255.0f));
        texture.push_back(static_cast<unsigned char>(pixel.g * 255.0f));
        texture.push_back(static_cast<unsigned char>(pixel.b * 255.0f));
        texture.push_back(255); // alpha channel - opaque
    }

    return 0;
}

int write_JPEG_file(const char *filename, uint width, uint height, bool buffers_swapped_since_render, bool print_messages) {
    if (print_messages) {
        std::cout << "writing JPEG image: " << filename << std::endl;
    }

    // Validate framebuffer completeness
    GLenum framebuffer_status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    if (framebuffer_status != GL_FRAMEBUFFER_COMPLETE) {
        helios_runtime_error("ERROR (write_JPEG_file): Framebuffer is not complete (status: " + std::to_string(framebuffer_status) + ")");
    }

    // Clear any existing OpenGL errors
    while (glGetError() != GL_NO_ERROR) {
    }

    const size_t bsize = 3 * width * height;
    std::vector<GLubyte> screen_shot_trans;
    screen_shot_trans.resize(bsize);

    // Set proper pixel alignment for reliable reading
    glPixelStorei(GL_PACK_ALIGNMENT, 1);

    // Deterministic buffer selection based on swap state tracking
    // If buffers have been swapped since last render, newest content is in GL_FRONT
    // If buffers have NOT been swapped since last render, newest content is in GL_BACK (current render target)
    GLenum error;
    if (buffers_swapped_since_render) {
        glReadBuffer(GL_FRONT);
        error = glGetError();
        if (error != GL_NO_ERROR) {
            // Fallback to back buffer if front buffer fails
            glReadBuffer(GL_BACK);
            error = glGetError();
            if (error != GL_NO_ERROR) {
                helios_runtime_error("ERROR (write_JPEG_file): Cannot set read buffer (error: " + std::to_string(error) + ")");
            }
        }
    } else {
        glReadBuffer(GL_BACK);
        error = glGetError();
        if (error != GL_NO_ERROR) {
            // Fallback to front buffer if back buffer fails
            glReadBuffer(GL_FRONT);
            error = glGetError();
            if (error != GL_NO_ERROR) {
                helios_runtime_error("ERROR (write_JPEG_file): Cannot set read buffer (error: " + std::to_string(error) + ")");
            }
        }
    }

    // Ensure all rendering commands complete before reading
    glFinish();

    // Read pixels with error checking
    glReadPixels(0, 0, scast<GLsizei>(width), scast<GLsizei>(height), GL_RGB, GL_UNSIGNED_BYTE, &screen_shot_trans[0]);
    error = glGetError();
    if (error != GL_NO_ERROR) {
        helios_runtime_error("ERROR (write_JPEG_file): glReadPixels failed (error: " + std::to_string(error) + ")");
    }

    // Check if we got all black pixels (common failure mode)
    bool all_black = true;
    for (size_t i = 0; i < bsize && all_black; i++) {
        if (screen_shot_trans[i] != 0) {
            all_black = false;
        }
    }

    if (all_black) {
        std::cout << "WARNING (write_JPEG_file): All pixels are black - this may indicate a timing or buffer issue" << std::endl;
    }

    // Convert to RGBcolor vector and use Context's writeJPEG
    std::vector<helios::RGBcolor> rgb_data;
    rgb_data.reserve(width * height);

    for (size_t i = 0; i < width * height; i++) {
        size_t byte_idx = i * 3;
        rgb_data.emplace_back(screen_shot_trans[byte_idx] / 255.0f, screen_shot_trans[byte_idx + 1] / 255.0f, screen_shot_trans[byte_idx + 2] / 255.0f);
    }

    helios::writeJPEG(filename, width, height, rgb_data);
    return 1;
}

int write_JPEG_file(const char *filename, uint width, uint height, const std::vector<helios::RGBcolor> &data, bool print_messages) {
    if (print_messages) {
        std::cout << "writing JPEG image: " << filename << std::endl;
    }

    helios::writeJPEG(filename, width, height, data);
    return 1;
}

int write_PNG_file(const char *filename, uint width, uint height, bool buffers_swapped_since_render, bool transparent_background, bool print_messages) {
    if (print_messages) {
        std::cout << "writing PNG image: " << filename << std::endl;
    }

    // Validate framebuffer completeness
    GLenum framebuffer_status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    if (framebuffer_status != GL_FRAMEBUFFER_COMPLETE) {
        helios_runtime_error("ERROR (write_PNG_file): Framebuffer is not complete (status: " + std::to_string(framebuffer_status) + ")");
    }

    // Clear any existing OpenGL errors
    while (glGetError() != GL_NO_ERROR) {
    }

    // Set proper pixel alignment for reliable reading
    glPixelStorei(GL_PACK_ALIGNMENT, 1);

    // Deterministic buffer selection based on swap state tracking
    GLenum error;
    if (buffers_swapped_since_render) {
        glReadBuffer(GL_FRONT);
        error = glGetError();
        if (error != GL_NO_ERROR) {
            // Fallback to back buffer if front buffer fails
            glReadBuffer(GL_BACK);
            error = glGetError();
            if (error != GL_NO_ERROR) {
                helios_runtime_error("ERROR (write_PNG_file): Cannot set read buffer (error: " + std::to_string(error) + ")");
            }
        }
    } else {
        glReadBuffer(GL_BACK);
        error = glGetError();
        if (error != GL_NO_ERROR) {
            // Fallback to front buffer if back buffer fails
            glReadBuffer(GL_FRONT);
            error = glGetError();
            if (error != GL_NO_ERROR) {
                helios_runtime_error("ERROR (write_PNG_file): Cannot set read buffer (error: " + std::to_string(error) + ")");
            }
        }
    }

    // Ensure all rendering commands complete before reading
    glFinish();

    std::vector<helios::RGBAcolor> rgba_data;
    rgba_data.reserve(width * height);

    if (transparent_background) {
        // Read RGBA pixels for transparency
        const size_t bsize = 4 * width * height;
        std::vector<GLubyte> screen_shot_trans(bsize);

        glReadPixels(0, 0, scast<GLsizei>(width), scast<GLsizei>(height), GL_RGBA, GL_UNSIGNED_BYTE, &screen_shot_trans[0]);
        error = glGetError();
        if (error != GL_NO_ERROR) {
            helios_runtime_error("ERROR (write_PNG_file): glReadPixels failed (error: " + std::to_string(error) + ")");
        }

        // Convert to RGBAcolor vector (glReadPixels returns bottom-to-top, so we need to flip vertically)
        for (int row = height - 1; row >= 0; row--) {
            for (size_t col = 0; col < width; col++) {
                size_t byte_idx = (row * width + col) * 4;
                rgba_data.emplace_back(screen_shot_trans[byte_idx] / 255.0f, screen_shot_trans[byte_idx + 1] / 255.0f, screen_shot_trans[byte_idx + 2] / 255.0f, screen_shot_trans[byte_idx + 3] / 255.0f);
            }
        }
    } else {
        // Read RGB pixels for opaque background
        const size_t bsize = 3 * width * height;
        std::vector<GLubyte> screen_shot_trans(bsize);

        glReadPixels(0, 0, scast<GLsizei>(width), scast<GLsizei>(height), GL_RGB, GL_UNSIGNED_BYTE, &screen_shot_trans[0]);
        error = glGetError();
        if (error != GL_NO_ERROR) {
            helios_runtime_error("ERROR (write_PNG_file): glReadPixels failed (error: " + std::to_string(error) + ")");
        }

        // Convert to RGBAcolor vector with opaque alpha (glReadPixels returns bottom-to-top, so we need to flip vertically)
        for (int row = height - 1; row >= 0; row--) {
            for (size_t col = 0; col < width; col++) {
                size_t byte_idx = (row * width + col) * 3;
                rgba_data.emplace_back(screen_shot_trans[byte_idx] / 255.0f, screen_shot_trans[byte_idx + 1] / 255.0f, screen_shot_trans[byte_idx + 2] / 255.0f, 1.0f);
            }
        }
    }

    helios::writePNG(filename, width, height, rgba_data);
    return 1;
}

int write_PNG_file(const char *filename, uint width, uint height, const std::vector<helios::RGBAcolor> &data, bool print_messages) {
    if (print_messages) {
        std::cout << "writing PNG image: " << filename << std::endl;
    }

    helios::writePNG(filename, width, height, data);
    return 1;
}

void read_png_file(const char *filename, std::vector<unsigned char> &texture, uint &height, uint &width) {
    std::vector<helios::RGBAcolor> rgba_data;
    helios::readPNG(filename, width, height, rgba_data);

    texture.clear();
    texture.reserve(width * height * 4);

    for (const auto &pixel: rgba_data) {
        texture.push_back(static_cast<unsigned char>(pixel.r * 255.0f));
        texture.push_back(static_cast<unsigned char>(pixel.g * 255.0f));
        texture.push_back(static_cast<unsigned char>(pixel.b * 255.0f));
        texture.push_back(static_cast<unsigned char>(pixel.a * 255.0f));
    }
}

Visualizer::Visualizer(uint Wdisplay) : colormap_current() {
    initialize(Wdisplay, uint(std::round(Wdisplay * 0.8)), 16, true, false);
}

Visualizer::Visualizer(uint Wdisplay, uint Hdisplay) : colormap_current() {
    initialize(Wdisplay, Hdisplay, 16, true, false);
}

//! Whether a token is safe to pass to helios::parse_int as a class ID
/**
 * helios::parse_int() catches std::invalid_argument but not std::out_of_range, so a token of many digits escapes it as a bare std::out_of_range rather than a Helios error. Nine digits cannot overflow an
 * int, so rejecting anything longer keeps the out-of-range case out of parse_int() entirely.
 */
static bool isPlausibleClassIDToken(const std::string &token) {
    if (token.empty() || token.length() > 9) {
        return false;
    }
    return std::all_of(token.begin(), token.end(), [](char c) { return c >= '0' && c <= '9'; });
}

std::vector<Visualizer::BoundingBox> Visualizer::readBoundingBoxFile(const std::string &bbox_file) {

    // helios::resolveFilePath() resolves an empty path to the working directory, which opens as an empty file
    if (bbox_file.empty()) {
        helios_runtime_error("ERROR (Visualizer::readBoundingBoxFile): The bounding box annotation file path is empty.");
    }
    std::ifstream file(helios::resolveFilePath(bbox_file));
    if (!file.is_open()) {
        helios_runtime_error("ERROR (Visualizer::readBoundingBoxFile): Could not open bounding box annotation file '" + bbox_file + "'. Check that the file exists and that you have permission to read it.");
    }

    std::vector<BoundingBox> bounding_boxes;
    std::string line;
    uint line_number = 0;

    while (std::getline(file, line)) {
        line_number++;

        // Every line written by RadiationModel::writeImageBoundingBoxes() is terminated with a newline, so a well-formed file always ends in a blank line.
        if (helios::trim_whitespace(line).empty()) {
            continue;
        }

        std::vector<std::string> fields;
        std::istringstream line_stream(line);
        std::string field;
        while (line_stream >> field) {
            fields.push_back(field);
        }

        const std::string location = "line " + std::to_string(line_number) + " of '" + bbox_file + "'";

        if (fields.size() != 5) {
            helios_runtime_error("ERROR (Visualizer::readBoundingBoxFile): Expected 5 whitespace-separated fields on " + location + " but found " + std::to_string(fields.size()) +
                                 ". Each line must be of the form 'class_ID x_center y_center width height'. The line was: '" + line + "'.");
        }

        BoundingBox box;

        int class_ID;
        if (!isPlausibleClassIDToken(fields.at(0)) || !helios::parse_int(fields.at(0), class_ID)) {
            helios_runtime_error("ERROR (Visualizer::readBoundingBoxFile): Could not read '" + fields.at(0) + "' on " + location + " as a class ID. The class ID must be a non-negative integer.");
        }
        box.class_ID = static_cast<uint>(class_ID);

        // Geometry fields are read in the order they are written: center first, then size.
        const std::vector<std::string> field_names{"x_center", "y_center", "width", "height"};
        float values[4];
        for (int i = 0; i < 4; i++) {
            if (!helios::parse_float(fields.at(i + 1), values[i])) {
                helios_runtime_error("ERROR (Visualizer::readBoundingBoxFile): Could not read '" + fields.at(i + 1) + "' on " + location + " as the " + field_names.at(i) + " of the box.");
            }
            if (values[i] < 0.f || values[i] > 1.f) {
                helios_runtime_error("ERROR (Visualizer::readBoundingBoxFile): The " + field_names.at(i) + " on " + location + " was " + std::to_string(values[i]) +
                                     ", which is outside the range [0,1]. Bounding box fields are normalized by the image dimensions.");
            }
        }

        if (values[2] <= 0.f || values[3] <= 0.f) {
            helios_runtime_error("ERROR (Visualizer::readBoundingBoxFile): The box on " + location + " has a width of " + std::to_string(values[2]) + " and a height of " + std::to_string(values[3]) +
                                 ". Both must be greater than zero.");
        }

        box.center = helios::make_vec2(values[0], values[1]);
        box.size = helios::make_vec2(values[2], values[3]);

        bounding_boxes.push_back(box);
    }

    return bounding_boxes;
}

std::map<uint, std::string> Visualizer::readBoundingBoxClassNames(const std::string &classes_file) {

    // helios::resolveFilePath() resolves an empty path to the working directory, which opens as an empty file
    if (classes_file.empty()) {
        helios_runtime_error("ERROR (Visualizer::readBoundingBoxClassNames): The class name file path is empty.");
    }
    std::ifstream file(helios::resolveFilePath(classes_file));
    if (!file.is_open()) {
        helios_runtime_error("ERROR (Visualizer::readBoundingBoxClassNames): Could not open class name file '" + classes_file + "'. Check that the file exists and that you have permission to read it.");
    }

    std::map<uint, std::string> class_names;
    std::string line;
    uint line_number = 0;
    uint implicit_class_ID = 0;

    while (std::getline(file, line)) {
        line_number++;

        const std::string trimmed_line = helios::trim_whitespace(line);
        if (trimmed_line.empty()) {
            continue;
        }

        // Detect the format line by line. A leading non-negative integer followed by at least one more token is the 'class_ID class_name' form written by RadiationModel::writeImageBoundingBoxes();
        // anything else is the Ultralytics form, in which the whole line is the name and the class ID is the position of the line in the file.
        const size_t first_token_end = trimmed_line.find_first_of(" \t");
        const std::string first_token = trimmed_line.substr(0, first_token_end);

        uint class_ID;
        std::string class_name;

        int parsed_class_ID;
        if (first_token_end != std::string::npos && isPlausibleClassIDToken(first_token) && helios::parse_int(first_token, parsed_class_ID)) {
            class_ID = static_cast<uint>(parsed_class_ID);
            // The name is the remainder of the line rather than the second token, so that names may contain spaces.
            class_name = helios::trim_whitespace(trimmed_line.substr(first_token_end));
        } else {
            class_ID = implicit_class_ID;
            class_name = trimmed_line;
        }
        implicit_class_ID++;

        if (class_names.find(class_ID) != class_names.end() && class_names.at(class_ID) != class_name) {
            helios_runtime_error("ERROR (Visualizer::readBoundingBoxClassNames): Class ID " + std::to_string(class_ID) + " is given two different names in '" + classes_file + "': '" + class_names.at(class_ID) +
                                 "' and '" + class_name + "' on line " + std::to_string(line_number) + ".");
        }

        class_names[class_ID] = class_name;
    }

    if (class_names.empty()) {
        helios_runtime_error("ERROR (Visualizer::readBoundingBoxClassNames): The class name file '" + classes_file + "' contains no class names.");
    }

    return class_names;
}

std::vector<Visualizer::SegmentationMask> Visualizer::readSegmentationMaskFile(const std::string &mask_file, const std::string &image_file) {

    // helios::resolveFilePath() resolves an empty path to the working directory, which opens as an empty file
    if (mask_file.empty()) {
        helios_runtime_error("ERROR (Visualizer::readSegmentationMaskFile): The segmentation mask file path is empty.");
    }
    std::ifstream file(helios::resolveFilePath(mask_file));
    if (!file.is_open()) {
        helios_runtime_error("ERROR (Visualizer::readSegmentationMaskFile): Could not open segmentation mask file '" + mask_file + "'. Check that the file exists and that you have permission to read it.");
    }

    nlohmann::json coco_json;
    try {
        file >> coco_json;
    } catch (const nlohmann::json::parse_error &e) {
        helios_runtime_error("ERROR (Visualizer::readSegmentationMaskFile): Could not parse '" + mask_file + "' as JSON: " + e.what());
    }

    for (const char *field: {"images", "annotations", "categories"}) {
        if (!coco_json.contains(field) || !coco_json[field].is_array()) {
            helios_runtime_error("ERROR (Visualizer::readSegmentationMaskFile): The file '" + mask_file + "' does not contain a '" + field +
                                 "' array, so it is not a COCO segmentation file. This file should be one written by RadiationModel::writeImageSegmentationMasks().");
        }
    }

    // Select the image whose annotations are wanted. Only the file name is compared, because the path recorded in the file is relative to wherever the writer ran, which is generally not where we are now.
    const nlohmann::json *selected_image = nullptr;
    if (image_file.empty()) {
        if (coco_json["images"].size() != 1) {
            helios_runtime_error("ERROR (Visualizer::readSegmentationMaskFile): The file '" + mask_file + "' describes " + std::to_string(coco_json["images"].size()) +
                                 " images, so the image whose masks should be read is ambiguous. Pass the image file explicitly.");
        }
        selected_image = &coco_json["images"].front();
    } else {
        const std::string image_filename = std::filesystem::path(image_file).filename().string();
        for (const auto &image: coco_json["images"]) {
            if (image.contains("file_name") && image["file_name"].is_string() && std::filesystem::path(image["file_name"].get<std::string>()).filename().string() == image_filename) {
                selected_image = &image;
                break;
            }
        }
        if (selected_image == nullptr) {
            helios_runtime_error("ERROR (Visualizer::readSegmentationMaskFile): No image named '" + image_filename + "' appears in the segmentation mask file '" + mask_file +
                                 "'. The mask file and the image do not correspond to each other.");
        }
    }

    if (!selected_image->contains("id") || !selected_image->contains("width") || !selected_image->contains("height")) {
        helios_runtime_error("ERROR (Visualizer::readSegmentationMaskFile): The selected 'images' entry of '" + mask_file + "' is missing one of the required 'id', 'width' or 'height' fields.");
    }
    const int selected_image_id = (*selected_image)["id"].get<int>();
    const vec2 image_size = make_vec2((*selected_image)["width"].get<float>(), (*selected_image)["height"].get<float>());
    if (image_size.x <= 0 || image_size.y <= 0) {
        helios_runtime_error("ERROR (Visualizer::readSegmentationMaskFile): The selected 'images' entry of '" + mask_file + "' has a width of " + std::to_string(image_size.x) + " and a height of " +
                             std::to_string(image_size.y) + ". Both must be positive.");
    }

    std::map<uint, std::string> category_names;
    for (const auto &category: coco_json["categories"]) {
        if (category.contains("id") && category.contains("name") && category["name"].is_string()) {
            category_names[category["id"].get<uint>()] = category["name"].get<std::string>();
        }
    }

    std::vector<SegmentationMask> masks;

    for (const auto &annotation: coco_json["annotations"]) {

        if (!annotation.contains("image_id") || annotation["image_id"].get<int>() != selected_image_id) {
            continue;
        }

        const std::string location = "annotation " + (annotation.contains("id") ? std::to_string(annotation["id"].get<int>()) : std::string("(no id)")) + " of '" + mask_file + "'";

        if (!annotation.contains("category_id")) {
            helios_runtime_error("ERROR (Visualizer::readSegmentationMaskFile): " + location + " has no 'category_id' field.");
        }

        SegmentationMask mask;
        mask.class_ID = annotation["category_id"].get<uint>();
        mask.image_size = image_size;
        if (category_names.find(mask.class_ID) != category_names.end()) {
            mask.class_name = category_names.at(mask.class_ID);
        } else if (!category_names.empty()) {
            helios_runtime_error("ERROR (Visualizer::readSegmentationMaskFile): " + location + " has class ID " + std::to_string(mask.class_ID) +
                                 ", which is not defined in the 'categories' array of the same file. The annotations and the categories do not correspond to each other.");
        }

        if (!annotation.contains("segmentation")) {
            helios_runtime_error("ERROR (Visualizer::readSegmentationMaskFile): " + location + " has no 'segmentation' field.");
        }
        const auto &segmentation = annotation["segmentation"];

        // The run-length encoded form of a COCO segmentation is an object holding "counts", rather than an array of polygons.
        if (segmentation.is_object()) {
            helios_runtime_error("ERROR (Visualizer::readSegmentationMaskFile): The 'segmentation' field of " + location +
                                 " is run-length encoded, which is not supported. Only polygon segmentations are supported, which is what RadiationModel::writeImageSegmentationMasks() writes.");
        }
        if (!segmentation.is_array()) {
            helios_runtime_error("ERROR (Visualizer::readSegmentationMaskFile): The 'segmentation' field of " + location + " is not an array of polygons.");
        }

        for (const auto &polygon: segmentation) {
            if (!polygon.is_array()) {
                helios_runtime_error("ERROR (Visualizer::readSegmentationMaskFile): The 'segmentation' field of " + location +
                                     " is a flat list of coordinates rather than a list of polygons. Each polygon must be given as its own array.");
            }
            if (polygon.size() % 2 != 0) {
                helios_runtime_error("ERROR (Visualizer::readSegmentationMaskFile): A polygon of " + location + " has " + std::to_string(polygon.size()) +
                                     " coordinates, which is an odd number. Coordinates must come in x,y pairs.");
            }
            if (polygon.size() < 6) {
                helios_runtime_error("ERROR (Visualizer::readSegmentationMaskFile): A polygon of " + location + " has " + std::to_string(polygon.size() / 2) + " vertices. A polygon must have at least 3.");
            }

            std::vector<vec2> vertices;
            vertices.reserve(polygon.size() / 2);
            for (size_t i = 0; i < polygon.size(); i += 2) {
                if (!polygon.at(i).is_number() || !polygon.at(i + 1).is_number()) {
                    helios_runtime_error("ERROR (Visualizer::readSegmentationMaskFile): A polygon of " + location + " contains a coordinate that is not a number.");
                }
                vertices.push_back(make_vec2(polygon.at(i).get<float>(), polygon.at(i + 1).get<float>()));
            }
            mask.polygons.push_back(std::move(vertices));
        }

        if (!mask.polygons.empty()) {
            masks.push_back(std::move(mask));
        }
    }

    return masks;
}

Visualizer::Visualizer(uint Wdisplay, uint Hdisplay, int aliasing_samples) : colormap_current() {
    initialize(Wdisplay, Hdisplay, aliasing_samples, true, false);
}

Visualizer::Visualizer(uint Wdisplay, uint Hdisplay, int aliasing_samples, bool window_decorations, bool headless) :
    colormap_current() {
    initialize(Wdisplay, Hdisplay, aliasing_samples, window_decorations, headless);
}

void Visualizer::openWindow() {
    // Open a window and create its OpenGL context
    GLFWwindow *_window = glfwCreateWindow(Wdisplay, Hdisplay, "Helios 3D Simulation", nullptr, nullptr);
    if (_window == nullptr) {
        std::string errorsrtring;
        errorsrtring.append("ERROR(Visualizer): Failed to initialize graphics.\n");
        errorsrtring.append("Common causes for this error:\n");
        errorsrtring.append("-- OSX\n  - Is XQuartz installed (xquartz.org) and configured as the default X11 window handler?  When running the visualizer, XQuartz should automatically open and appear in the dock, indicating it is working.\n");
        errorsrtring.append("-- Linux\n  - Are you running this program remotely via SSH? Remote X11 graphics along with OpenGL are not natively supported.  Installing and using VirtualGL is a good solution for this (virtualgl.org).\n");
        helios_runtime_error(errorsrtring);
    }
    glfwMakeContextCurrent(_window);

    // Associate this Visualizer instance with the GLFW window so that
    // callbacks have access to it.
    glfwSetWindowUserPointer(_window, this);

    // Ensure we can capture the escape key being pressed below
    glfwSetInputMode(_window, GLFW_STICKY_KEYS, GL_TRUE);

    window = (void *) _window;

    int window_width, window_height;
    glfwGetWindowSize(_window, &window_width, &window_height);

    int framebuffer_width, framebuffer_height;
    glfwGetFramebufferSize(_window, &framebuffer_width, &framebuffer_height);

    Wframebuffer = uint(framebuffer_width);
    Hframebuffer = uint(framebuffer_height);

    if (window_width < Wdisplay || window_height < Hdisplay) {
        std::cerr << "WARNING (Visualizer): requested size of window is larger than the screen area." << std::endl;
        Wdisplay = uint(window_width);
        Hdisplay = uint(window_height);
    }

    glfwSetWindowSize(_window, window_width, window_height);

    // Allow the window to freely resize so that entering full-screen
    // results in the framebuffer matching the display resolution.
    // This prevents the operating system from simply scaling the
    // window contents, which can skew geometry.
    glfwSetWindowAspectRatio(_window, GLFW_DONT_CARE, GLFW_DONT_CARE);

    // Register callbacks so that window and framebuffer size changes
    // properly update the internal dimensions used for rendering.
    glfwSetWindowSizeCallback(_window, Visualizer::windowResizeCallback);
    glfwSetFramebufferSizeCallback(_window, Visualizer::framebufferResizeCallback);

    // Initialize GLEW
    glewExperimental = GL_TRUE; // Needed in core profile
    GLenum glew_result = glewInit();
    if (glew_result != GLEW_OK) {
        std::string error_msg = "ERROR (Visualizer): Failed to initialize GLEW. ";
        error_msg += "GLEW error: " + std::string((const char *) glewGetErrorString(glew_result));
        helios_runtime_error(error_msg);
    }

    // Check for and handle the expected GL_INVALID_ENUM error from glewExperimental
    // This is a known issue with glewExperimental on some OpenGL implementations
    GLenum gl_error = glGetError();
    if (gl_error != GL_NO_ERROR && gl_error != GL_INVALID_ENUM) {
        std::string error_msg = "ERROR (Visualizer): Unexpected OpenGL error after GLEW initialization: ";
        error_msg += std::to_string(gl_error);
        helios_runtime_error(error_msg);
    }
}


bool Visualizer::createEGLContext() {
#ifndef HELIOS_VISUALIZER_EGL
    return false;
#else
    auto queryDevices = (PFNEGLQUERYDEVICESEXTPROC) eglGetProcAddress("eglQueryDevicesEXT");
    auto getPlatformDisplay = (PFNEGLGETPLATFORMDISPLAYEXTPROC) eglGetProcAddress("eglGetPlatformDisplayEXT");
    if (queryDevices == nullptr || getPlatformDisplay == nullptr) {
        // EGL_EXT_platform_device is what allows binding to a GPU with no display server. Without
        // it EGL still needs a native display and offers nothing over the GLFW path.
        return false;
    }

    constexpr EGLint max_devices = 16;
    EGLDeviceEXT devices[max_devices];
    EGLint device_count = 0;
    if (queryDevices(max_devices, devices, &device_count) == EGL_FALSE || device_count == 0) {
        return false;
    }

    const EGLint config_attributes[] = {EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT, EGL_NONE};
    const EGLint context_attributes[] = {EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 3, EGL_NONE};

    // Devices are tried in order. A node commonly enumerates several, most of which fail to
    // initialize (they are display connectors with nothing attached), and the software rasterizer
    // may appear alongside the GPU. The first device that yields a working 3.3 context wins.
    // A display that another Visualizer is rendering through must stay initialized: terminating it would destroy that Visualizer's context.
    auto terminateDisplayIfUnused = [](EGLDisplay display) {
        if (egl_display_reference_count[(void *) display] == 0) {
            eglTerminate(display);
        }
    };

    for (EGLint i = 0; i < device_count; i++) {
        EGLDisplay display = getPlatformDisplay(EGL_PLATFORM_DEVICE_EXT, devices[i], nullptr);
        if (display == EGL_NO_DISPLAY) {
            continue;
        }
        EGLint major = 0, minor = 0;
        if (eglInitialize(display, &major, &minor) == EGL_FALSE) {
            continue;
        }
        EGLConfig config;
        EGLint config_count = 0;
        if (eglChooseConfig(display, config_attributes, &config, 1, &config_count) == EGL_FALSE || config_count == 0) {
            terminateDisplayIfUnused(display);
            continue;
        }
        // Desktop OpenGL, not OpenGL ES: the shaders are GLSL 3.30 core.
        if (eglBindAPI(EGL_OPENGL_API) == EGL_FALSE) {
            terminateDisplayIfUnused(display);
            continue;
        }
        EGLContext egl_ctx = eglCreateContext(display, config, EGL_NO_CONTEXT, context_attributes);
        if (egl_ctx == EGL_NO_CONTEXT) {
            terminateDisplayIfUnused(display);
            continue;
        }
        // Surfaceless: all drawing goes to framebuffer objects, which is what headless rendering
        // does anyway (see setupOffscreenFramebuffer()).
        if (eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, egl_ctx) == EGL_FALSE) {
            eglDestroyContext(display, egl_ctx);
            terminateDisplayIfUnused(display);
            continue;
        }

        egl_display = (void *) display;
        egl_context = (void *) egl_ctx;
        egl_display_reference_count[egl_display]++;
        window = nullptr;

        // Offscreen rendering is sized from the requested display size, not from any window.
        Wframebuffer = Wdisplay;
        Hframebuffer = Hdisplay;
        return true;
    }

    return false;
#endif
}

void Visualizer::destroyEGLContext() {
#ifdef HELIOS_VISUALIZER_EGL
    if (egl_context != nullptr) {
        EGLDisplay display = (EGLDisplay) egl_display;
        if (eglGetCurrentContext() == (EGLContext) egl_context) {
            eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
        }
        eglDestroyContext(display, (EGLContext) egl_context);
        int &display_users = egl_display_reference_count[egl_display];
        display_users--;
        if (display_users <= 0) {
            egl_display_reference_count.erase(egl_display);
            eglTerminate(display);
        }
    }
#endif
    egl_context = nullptr;
    egl_display = nullptr;
}

bool Visualizer::tryMakeContextCurrent() const noexcept {
#ifdef HELIOS_VISUALIZER_EGL
    if (egl_context != nullptr) {
        if (eglGetCurrentContext() == (EGLContext) egl_context) {
            return true;
        }
        return eglMakeCurrent((EGLDisplay) egl_display, EGL_NO_SURFACE, EGL_NO_SURFACE, (EGLContext) egl_context) == EGL_TRUE;
    }
#endif
    if (window != nullptr) {
        GLFWwindow *own_window = scast<GLFWwindow *>(window);
        if (glfwGetCurrentContext() != own_window) {
            glfwMakeContextCurrent(own_window);
        }
        return glfwGetCurrentContext() == own_window;
    }
    return false;
}

void Visualizer::makeContextCurrent(const char *caller) const {
    if (!tryMakeContextCurrent()) {
        helios_runtime_error("ERROR (" + std::string(caller) +
                             "): Could not make this Visualizer's OpenGL context current, so it cannot draw or read back. The Visualizer has no window or EGL context, or the graphics driver refused to switch to it.");
    }
}

void Visualizer::createOffscreenContext() {
    // Create an offscreen context for headless rendering
    // This avoids the need for a display server on CI systems
    //
    // NOTE: On macOS, you may see OpenGL warnings like:
    // "UNSUPPORTED (log once): POSSIBLE ISSUE: unit 6 GLD_TEXTURE_INDEX_2D is unloadable..."
    // This is a known macOS OpenGL driver warning in headless mode and is harmless.

    // Check for environment variables that indicate CI/headless operation
    const char *ci_env = std::getenv("CI");
    const char *display_env = std::getenv("DISPLAY");
    const char *force_offscreen = std::getenv("HELIOS_FORCE_OFFSCREEN");

    bool is_ci = (ci_env != nullptr && std::string(ci_env) == "true");
    bool has_display = (display_env != nullptr && std::strlen(display_env) > 0);
    bool force_software = (force_offscreen != nullptr && std::string(force_offscreen) == "1");

    // NOTE: Don't call glfwDefaultWindowHints() here - it was already called in initialize()
    // We're just adding headless-specific hints on top of the common hints

    // Configure GLFW window hints for optimal CI compatibility
    glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
    glfwWindowHint(GLFW_CONTEXT_CREATION_API, GLFW_NATIVE_CONTEXT_API);

#if __APPLE__
    // On macOS, configure for better CI compatibility
    glfwWindowHint(GLFW_DOUBLEBUFFER, GLFW_FALSE); // Disable double buffering for offscreen
    if (is_ci || force_software) {
        // In CI environments, prefer compatibility profile for better software rendering support
        glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_COMPAT_PROFILE);
    }
#elif __linux__
    // On Linux, detect and configure for software rendering if needed
    if (is_ci && !has_display) {
        // Likely a headless CI environment - use software rendering hints
        glfwWindowHint(GLFW_DOUBLEBUFFER, GLFW_FALSE);
        glfwWindowHint(GLFW_SAMPLES, 0); // Disable multisampling for software rendering
    }
#elif _WIN32
    // On Windows, configure for CI environments
    if (is_ci || force_software) {
        glfwWindowHint(GLFW_DOUBLEBUFFER, GLFW_FALSE);
    }
#endif

    // Create a minimal 1x1 window for the OpenGL context
    // This window will be invisible but provides the necessary OpenGL context
    GLFWwindow *_window = glfwCreateWindow(1, 1, "Helios Offscreen", nullptr, nullptr);

    if (_window == nullptr) {
        // Failed to create even an offscreen context - provide platform-specific guidance
        std::string error_msg = "ERROR (Visualizer::createOffscreenContext): Unable to create OpenGL context for headless rendering.\n";
        error_msg += "This typically occurs in CI environments without GPU drivers or display servers.\n";
        error_msg += "Platform-specific solutions:\n";

#if __APPLE__
        error_msg += "-- macOS CI: Install Xcode command line tools and ensure graphics frameworks are available\n";
        error_msg += "-- Try setting HELIOS_FORCE_OFFSCREEN=1 environment variable\n";
        error_msg += "-- Consider using a macOS runner with graphics support\n";
#elif __linux__
        error_msg += "-- Linux CI: Install virtual display server: apt-get install xvfb\n";
        error_msg += "-- Start virtual display: Xvfb :99 -screen 0 1024x768x24 &\n";
        error_msg += "-- Set display variable: export DISPLAY=:99\n";
        error_msg += "-- Install Mesa software rendering: apt-get install mesa-utils libgl1-mesa-dev\n";
        error_msg += "-- Force software rendering: export LIBGL_ALWAYS_SOFTWARE=1\n";
#elif _WIN32
        error_msg += "-- Windows CI: Ensure OpenGL drivers are available\n";
        error_msg += "-- Install Mesa3D for software rendering\n";
        error_msg += "-- Try using a Windows runner with graphics support\n";
#endif
        error_msg += "-- Alternative: Skip visualizer tests in CI with conditional test execution\n";
        error_msg += "-- Set HELIOS_FORCE_OFFSCREEN=1 to attempt software rendering";

        helios_runtime_error(error_msg);
    }

    glfwMakeContextCurrent(_window);
    window = (void *) _window;

    // Verify the context is current and functional
    const char *gl_version = (const char *) glGetString(GL_VERSION);
    if (gl_version == nullptr) {
        glfwDestroyWindow(_window);
        helios_runtime_error("ERROR (Visualizer::createOffscreenContext): Failed to obtain OpenGL version. Context creation failed.");
    }

    // Set framebuffer dimensions to match requested display size for offscreen rendering
    Wframebuffer = Wdisplay;
    Hframebuffer = Hdisplay;

    // Initialize offscreen framebuffer for true headless rendering
    // Delay this until after GLEW initialization
    // setupOffscreenFramebuffer();

    // Note: In headless mode, we won't set up window callbacks since there's no user interaction
}

void Visualizer::createShadowMapPlaceholderTexture() {

    if (shadow_map_placeholder_texture != 0) {
        return; // already created
    }

    glActiveTexture(GL_TEXTURE1);
    glGenTextures(1, &shadow_map_placeholder_texture);
    glBindTexture(GL_TEXTURE_2D_ARRAY, shadow_map_placeholder_texture);

    // A depth of 1 is the far plane, so the shader's "fragment is no farther than the occluder"
    // comparison always passes against the placeholder and no fragment is ever darkened by it.
    const GLfloat far_plane_depth = 1.f;
    glTexImage3D(GL_TEXTURE_2D_ARRAY, 0, GL_DEPTH_COMPONENT32F, 1, 1, 1, 0, GL_DEPTH_COMPONENT, GL_FLOAT, &far_plane_depth);

    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    // The shader samples it through a shadow sampler, which requires depth comparison to be enabled.
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_COMPARE_FUNC, GL_LEQUAL);

    glActiveTexture(GL_TEXTURE0);

    if (!checkerrors()) {
        helios_runtime_error("ERROR (Visualizer::createShadowMapPlaceholderTexture): OpenGL setup failed while creating the placeholder shadow-map texture.");
    }
}

void Visualizer::createShadowFramebuffer() {

    if (framebufferID != 0) {
        return; // already created
    }

    // The shadow map is large (four 4096x4096 cascades by default, i.e. 256 MB at 32-bit depth), so
    // it is created here on first use rather than in initialize(). Clamp it to what the driver
    // actually supports: nothing else validates shadow_buffer_size against this limit, and
    // software rasterizers in CI environments can report a small maximum texture size.
    GLint max_texture_size_supported = 0;
    glGetIntegerv(GL_MAX_TEXTURE_SIZE, &max_texture_size_supported);
    if (max_texture_size_supported > 0 && (GLint(shadow_buffer_size.x) > max_texture_size_supported || GLint(shadow_buffer_size.y) > max_texture_size_supported)) {
        shadow_buffer_size = make_uint2(uint(max_texture_size_supported), uint(max_texture_size_supported));
    }

    // The framebuffer, which regroups 0, 1, or more textures, and 0 or 1 depth buffer.
    glGenFramebuffers(1, &framebufferID);
    glBindFramebuffer(GL_FRAMEBUFFER, framebufferID);

    // Depth texture array, one layer per cascade
    glActiveTexture(GL_TEXTURE1);
    glGenTextures(1, &depthTexture);
    glBindTexture(GL_TEXTURE_2D_ARRAY, depthTexture);
    glTexImage3D(GL_TEXTURE_2D_ARRAY, 0, GL_DEPTH_COMPONENT32F, shadow_buffer_size.x, shadow_buffer_size.y, shadow_cascade_count, 0, GL_DEPTH_COMPONENT, GL_FLOAT, nullptr);

    // Hardware depth comparison with linear filtering: each lookup returns the lit fraction of the
    // 2x2 texels around it, which the shader's PCF taps then average into a soft edge.
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_COMPARE_FUNC, GL_LEQUAL);

    // clamp to border so any lookup outside [0,1] compares against 1.0 (no shadow)
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);
    GLfloat borderColor[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    glTexParameterfv(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_BORDER_COLOR, borderColor);

    if (!checkerrors()) {
        helios_runtime_error("ERROR (Visualizer::createShadowFramebuffer): OpenGL setup failed during texture configuration. "
                             "This may indicate graphics driver issues or insufficient OpenGL support.");
    }

    // restore default active texture for subsequent texture setup
    glActiveTexture(GL_TEXTURE0);

    // Attach the first cascade for the completeness check; renderShadowCascades() attaches each layer in turn.
    glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, depthTexture, 0, 0);

    glDrawBuffer(GL_NONE); // No color buffer is drawn to.

    // Always check that our framebuffer is ok
    int max_checks = 10000;
    int checks = 0;
    while (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE && checks < max_checks) {
        checks++;
    }
    // Check framebuffer completeness instead of using assert
    GLenum framebuffer_status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    if (framebuffer_status != GL_FRAMEBUFFER_COMPLETE) {
        std::string error_message = "ERROR (Visualizer::createShadowFramebuffer): Shadow-map framebuffer is incomplete. Status: ";
        switch (framebuffer_status) {
            case GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT:
                error_message += "GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT - Framebuffer attachment is incomplete";
                break;
            case GL_FRAMEBUFFER_INCOMPLETE_MISSING_ATTACHMENT:
                error_message += "GL_FRAMEBUFFER_INCOMPLETE_MISSING_ATTACHMENT - No attachments";
                break;
            case GL_FRAMEBUFFER_UNSUPPORTED:
                error_message += "GL_FRAMEBUFFER_UNSUPPORTED - Unsupported framebuffer format";
                break;
            default:
                error_message += "Unknown framebuffer error code: " + std::to_string(framebuffer_status);
                break;
        }
        error_message += ". This typically occurs in CI environments with limited graphics support or missing GPU drivers.";
        helios_runtime_error(error_message);
    }

    // Restore the default framebuffer binding; the caller binds its own render target.
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    // Finished OpenGL setup
    // Check for OpenGL errors after framebuffer setup
    if (!checkerrors()) {
        helios_runtime_error("ERROR (Visualizer::createShadowFramebuffer): Framebuffer setup failed. "
                             "This indicates issues with OpenGL framebuffer operations, often related to graphics driver limitations or insufficient resources.");
    }
}

void Visualizer::createLightSourceShadowFramebuffer(uint slot_count) {

    // One light source takes six layers, the faces of a cube around it
    const uint layer_count = 6 * slot_count;
    const std::string size_description = std::to_string(slot_count) + " light source(s) at a shadow resolution of " + std::to_string(light_source_shadow_resolution) + " (" +
                                         std::to_string(size_t(layer_count) * light_source_shadow_resolution * light_source_shadow_resolution * 4 / (1024 * 1024)) + " MB)";

    GLint max_texture_size_supported = 0;
    GLint max_layers_supported = 0;
    glGetIntegerv(GL_MAX_TEXTURE_SIZE, &max_texture_size_supported);
    glGetIntegerv(GL_MAX_ARRAY_TEXTURE_LAYERS, &max_layers_supported);
    if (GLint(light_source_shadow_resolution) > max_texture_size_supported || GLint(layer_count) > max_layers_supported) {
        helios_runtime_error("ERROR (Visualizer::createLightSourceShadowFramebuffer): The shadow maps of " + size_description + " need a texture of " + std::to_string(light_source_shadow_resolution) + " texels a side with " +
                             std::to_string(layer_count) + " layers, but the graphics driver supports at most " + std::to_string(max_texture_size_supported) + " texels a side and " + std::to_string(max_layers_supported) +
                             " layers. Lower the resolution with Visualizer::setLightSourceShadowResolution(), or turn the shadows of some light sources off with Visualizer::disableLightSourceShadows().");
    }

    // Whatever shadow maps there were are gone from here on, whether or not the new texture can be made
    auto discardShadowMaps = [this]() {
        if (light_source_shadow_texture != 0) {
            glDeleteTextures(1, &light_source_shadow_texture);
            light_source_shadow_texture = 0;
        }
        light_source_shadow_slot_count = 0;
        light_source_shadow_texture_resolution = 0;
        for (auto &[light_ID, light_source]: light_sources) {
            light_source.shadow_slot = -1;
            light_source.shadow_map_drawn = false;
        }
    };
    discardShadowMaps();
    if (light_source_shadow_framebuffer == 0) {
        glGenFramebuffers(1, &light_source_shadow_framebuffer);
    }

    glActiveTexture(GL_TEXTURE14);
    glGenTextures(1, &light_source_shadow_texture);
    glBindTexture(GL_TEXTURE_2D_ARRAY, light_source_shadow_texture);
    glTexImage3D(GL_TEXTURE_2D_ARRAY, 0, GL_DEPTH_COMPONENT32F, light_source_shadow_resolution, light_source_shadow_resolution, layer_count, 0, GL_DEPTH_COMPONENT, GL_FLOAT, nullptr);

    // Hardware depth comparison with linear filtering, as for the cascades of the directional light: each lookup returns the lit fraction of the 2x2
    // texels around it. A lookup never leaves the face it was aimed at, so the edge is clamped.
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_COMPARE_FUNC, GL_LEQUAL);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glActiveTexture(GL_TEXTURE0);

    if (!checkerrors()) {
        discardShadowMaps();
        helios_runtime_error("ERROR (Visualizer::createLightSourceShadowFramebuffer): The graphics driver could not create the texture for the shadow maps of " + size_description +
                             ". Lower the resolution with Visualizer::setLightSourceShadowResolution(), or turn the shadows of some light sources off with Visualizer::disableLightSourceShadows().");
    }

    // Attach the first layer for the completeness check; renderLightSourceShadowMaps() attaches each layer in turn
    glBindFramebuffer(GL_FRAMEBUFFER, light_source_shadow_framebuffer);
    glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, light_source_shadow_texture, 0, 0);
    glDrawBuffer(GL_NONE); // No color buffer is drawn to
    glReadBuffer(GL_NONE);
    const GLenum framebuffer_status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    if (framebuffer_status != GL_FRAMEBUFFER_COMPLETE || !checkerrors()) {
        discardShadowMaps();
        helios_runtime_error("ERROR (Visualizer::createLightSourceShadowFramebuffer): The framebuffer for the shadow maps of the light sources is incomplete (status " + std::to_string(framebuffer_status) +
                             "). This typically occurs in environments with limited graphics support or missing GPU drivers. The light sources can be used without shadows by calling Visualizer::disableLightSourceShadows() for each.");
    }

    light_source_shadow_slot_count = slot_count;
    light_source_shadow_texture_resolution = light_source_shadow_resolution;
}

void Visualizer::setupOffscreenFramebuffer() {
    // Create a complete framebuffer for offscreen rendering with both color and depth attachments
    // This enables full OpenGL testing in CI environments

    // Validate OpenGL context and required extensions are available
    const char *gl_version = (const char *) glGetString(GL_VERSION);
    if (gl_version == nullptr) {
        helios_runtime_error("ERROR (Visualizer::setupOffscreenFramebuffer): OpenGL context is not valid - unable to retrieve version string.");
    }

    // Check for framebuffer object support (OpenGL 3.0+ or ARB_framebuffer_object extension)
    if (!GLEW_VERSION_3_0 && !GLEW_ARB_framebuffer_object) {
        helios_runtime_error("ERROR (Visualizer::setupOffscreenFramebuffer): OpenGL context does not support framebuffer objects (requires OpenGL 3.0+ or ARB_framebuffer_object extension).");
    }

    // Validate framebuffer dimensions (must be positive and within reasonable limits)
    if (Wframebuffer == 0 || Hframebuffer == 0) {
        helios_runtime_error("ERROR (Visualizer::setupOffscreenFramebuffer): Invalid framebuffer dimensions (" + std::to_string(Wframebuffer) + "x" + std::to_string(Hframebuffer) + "). Dimensions must be positive.");
    }

    // Get maximum texture size to validate our request
    GLint max_texture_size;
    glGetIntegerv(GL_MAX_TEXTURE_SIZE, &max_texture_size);
    if (static_cast<GLint>(Wframebuffer) > max_texture_size || static_cast<GLint>(Hframebuffer) > max_texture_size) {
        helios_runtime_error("ERROR (Visualizer::setupOffscreenFramebuffer): Requested framebuffer size (" + std::to_string(Wframebuffer) + "x" + std::to_string(Hframebuffer) + ") exceeds maximum texture size (" + std::to_string(max_texture_size) +
                             ").");
    }

    // Ensure we start with a clean OpenGL state
    if (!checkerrors()) {
        helios_runtime_error("ERROR (Visualizer::setupOffscreenFramebuffer): OpenGL errors detected before framebuffer setup.");
    }

    // Generate the framebuffer with error checking
    glGenFramebuffers(1, &offscreenFramebufferID);
    GLenum error = glGetError();
    if (error != GL_NO_ERROR || offscreenFramebufferID == 0) {
        helios_runtime_error("ERROR (Visualizer::setupOffscreenFramebuffer): Failed to generate framebuffer object. OpenGL error: " + std::to_string(error));
    }

    glBindFramebuffer(GL_FRAMEBUFFER, offscreenFramebufferID);
    error = glGetError();
    if (error != GL_NO_ERROR) {
        glDeleteFramebuffers(1, &offscreenFramebufferID);
        offscreenFramebufferID = 0;
        helios_runtime_error("ERROR (Visualizer::setupOffscreenFramebuffer): Failed to bind framebuffer object. OpenGL error: " + std::to_string(error));
    }

    // Create color texture attachment with comprehensive error checking
    glGenTextures(1, &offscreenColorTexture);
    error = glGetError();
    if (error != GL_NO_ERROR || offscreenColorTexture == 0) {
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glDeleteFramebuffers(1, &offscreenFramebufferID);
        offscreenFramebufferID = 0;
        helios_runtime_error("ERROR (Visualizer::setupOffscreenFramebuffer): Failed to generate color texture. OpenGL error: " + std::to_string(error));
    }

    glBindTexture(GL_TEXTURE_2D, offscreenColorTexture);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, static_cast<GLsizei>(Wframebuffer), static_cast<GLsizei>(Hframebuffer), 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    error = glGetError();
    if (error != GL_NO_ERROR) {
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glDeleteTextures(1, &offscreenColorTexture);
        glDeleteFramebuffers(1, &offscreenFramebufferID);
        offscreenColorTexture = 0;
        offscreenFramebufferID = 0;
        helios_runtime_error("ERROR (Visualizer::setupOffscreenFramebuffer): Failed to create color texture storage. OpenGL error: " + std::to_string(error) + ". This may indicate insufficient GPU memory or unsupported texture format.");
    }

    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, offscreenColorTexture, 0);

    // Create depth texture attachment with error checking
    glGenTextures(1, &offscreenDepthTexture);
    error = glGetError();
    if (error != GL_NO_ERROR || offscreenDepthTexture == 0) {
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glDeleteTextures(1, &offscreenColorTexture);
        glDeleteFramebuffers(1, &offscreenFramebufferID);
        offscreenColorTexture = 0;
        offscreenFramebufferID = 0;
        helios_runtime_error("ERROR (Visualizer::setupOffscreenFramebuffer): Failed to generate depth texture. OpenGL error: " + std::to_string(error));
    }

    glBindTexture(GL_TEXTURE_2D, offscreenDepthTexture);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT24, static_cast<GLsizei>(Wframebuffer), static_cast<GLsizei>(Hframebuffer), 0, GL_DEPTH_COMPONENT, GL_FLOAT, nullptr);
    error = glGetError();
    if (error != GL_NO_ERROR) {
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glDeleteTextures(1, &offscreenDepthTexture);
        glDeleteTextures(1, &offscreenColorTexture);
        glDeleteFramebuffers(1, &offscreenFramebufferID);
        offscreenDepthTexture = 0;
        offscreenColorTexture = 0;
        offscreenFramebufferID = 0;
        helios_runtime_error("ERROR (Visualizer::setupOffscreenFramebuffer): Failed to create depth texture storage. OpenGL error: " + std::to_string(error) + ". This may indicate insufficient GPU memory or unsupported depth format.");
    }

    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, offscreenDepthTexture, 0);

    // Check framebuffer completeness with detailed error reporting
    GLenum framebuffer_status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    if (framebuffer_status != GL_FRAMEBUFFER_COMPLETE) {
        // Clean up before throwing error
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        cleanupOffscreenFramebuffer();

        std::string error_message = "ERROR (Visualizer::setupOffscreenFramebuffer): Offscreen framebuffer is not complete. Status: ";
        switch (framebuffer_status) {
            case GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT:
                error_message += "GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT - One or more attachment points are not framebuffer attachment complete";
                break;
            case GL_FRAMEBUFFER_INCOMPLETE_MISSING_ATTACHMENT:
                error_message += "GL_FRAMEBUFFER_INCOMPLETE_MISSING_ATTACHMENT - No images are attached to the framebuffer";
                break;
            case GL_FRAMEBUFFER_INCOMPLETE_DRAW_BUFFER:
                error_message += "GL_FRAMEBUFFER_INCOMPLETE_DRAW_BUFFER - Draw buffer configuration error";
                break;
            case GL_FRAMEBUFFER_INCOMPLETE_READ_BUFFER:
                error_message += "GL_FRAMEBUFFER_INCOMPLETE_READ_BUFFER - Read buffer configuration error";
                break;
            case GL_FRAMEBUFFER_UNSUPPORTED:
                error_message += "GL_FRAMEBUFFER_UNSUPPORTED - Combination of internal formats is not supported";
                break;
            case GL_FRAMEBUFFER_INCOMPLETE_MULTISAMPLE:
                error_message += "GL_FRAMEBUFFER_INCOMPLETE_MULTISAMPLE - Multisample configuration error";
                break;
            default:
                error_message += "Unknown framebuffer error (code: " + std::to_string(framebuffer_status) + ")";
                break;
        }
        error_message += ". This typically occurs in virtualized graphics environments or with limited OpenGL driver support.";
        helios_runtime_error(error_message);
    }

    // Multisampled attachments, which headless rendering draws into and which are blit-resolved into
    // the single-sampled color texture above before readback. Without this, headless renders are
    // fully aliased on every edge while windowed renders are not, because the window's own default
    // framebuffer is multisampled and this one is not.
    if (antialiasing_sample_count > 1) {

        // A driver may support fewer samples than requested; asking for more than GL_MAX_SAMPLES is
        // an error rather than a silent clamp, so the request is clamped here.
        GLint max_samples = 0;
        glGetIntegerv(GL_MAX_SAMPLES, &max_samples);
        const GLsizei samples = static_cast<GLsizei>(std::min(antialiasing_sample_count, std::max(1, int(max_samples))));

        if (samples > 1) {

            glGenFramebuffers(1, &offscreenMultisampleFramebufferID);
            glBindFramebuffer(GL_FRAMEBUFFER, offscreenMultisampleFramebufferID);

            glGenRenderbuffers(1, &offscreenMultisampleColorBuffer);
            glBindRenderbuffer(GL_RENDERBUFFER, offscreenMultisampleColorBuffer);
            glRenderbufferStorageMultisample(GL_RENDERBUFFER, samples, GL_RGBA8, static_cast<GLsizei>(Wframebuffer), static_cast<GLsizei>(Hframebuffer));
            glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, offscreenMultisampleColorBuffer);

            glGenRenderbuffers(1, &offscreenMultisampleDepthBuffer);
            glBindRenderbuffer(GL_RENDERBUFFER, offscreenMultisampleDepthBuffer);
            glRenderbufferStorageMultisample(GL_RENDERBUFFER, samples, GL_DEPTH_COMPONENT24, static_cast<GLsizei>(Wframebuffer), static_cast<GLsizei>(Hframebuffer));
            glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, offscreenMultisampleDepthBuffer);

            glBindRenderbuffer(GL_RENDERBUFFER, 0);

            // Multisampled attachments are an optimization, not a requirement: if the driver cannot
            // provide them, fall back to the single-sampled framebuffer rather than failing the
            // render outright. The image is aliased, which is exactly the previous behavior.
            const GLenum multisample_status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
            if (multisample_status != GL_FRAMEBUFFER_COMPLETE || glGetError() != GL_NO_ERROR) {
                glBindFramebuffer(GL_FRAMEBUFFER, 0);
                glDeleteRenderbuffers(1, &offscreenMultisampleColorBuffer);
                glDeleteRenderbuffers(1, &offscreenMultisampleDepthBuffer);
                glDeleteFramebuffers(1, &offscreenMultisampleFramebufferID);
                offscreenMultisampleColorBuffer = 0;
                offscreenMultisampleDepthBuffer = 0;
                offscreenMultisampleFramebufferID = 0;
            }
        }
    }

    // Restore default framebuffer
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    // Final error check
    if (!checkerrors()) {
        cleanupOffscreenFramebuffer();
        helios_runtime_error("ERROR (Visualizer::setupOffscreenFramebuffer): OpenGL errors occurred during offscreen framebuffer setup completion.");
    }
}

bool Visualizer::isHeadlessMultisamplingActive() const {
    return offscreenMultisampleFramebufferID != 0;
}

void Visualizer::resolveOffscreenMultisampleFramebuffer() const {

    if (offscreenMultisampleFramebufferID == 0 || offscreenFramebufferID == 0) {
        return;
    }

    glBindFramebuffer(GL_READ_FRAMEBUFFER, offscreenMultisampleFramebufferID);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, offscreenFramebufferID);
    glBlitFramebuffer(0, 0, static_cast<GLint>(Wframebuffer), static_cast<GLint>(Hframebuffer), 0, 0, static_cast<GLint>(Wframebuffer), static_cast<GLint>(Hframebuffer), GL_COLOR_BUFFER_BIT, GL_NEAREST);

    // Leave the single-sampled framebuffer bound: callers read pixels from it immediately after.
    glBindFramebuffer(GL_FRAMEBUFFER, offscreenFramebufferID);
}

void Visualizer::cleanupOffscreenFramebuffer() {
    // Clean up offscreen rendering resources safely
    // Only attempt cleanup if we have a valid OpenGL context
    if (window != nullptr) {
        if (offscreenFramebufferID != 0) {
            glDeleteFramebuffers(1, &offscreenFramebufferID);
            offscreenFramebufferID = 0;
        }
        if (offscreenColorTexture != 0) {
            glDeleteTextures(1, &offscreenColorTexture);
            offscreenColorTexture = 0;
        }
        if (offscreenMultisampleFramebufferID != 0) {
            glDeleteFramebuffers(1, &offscreenMultisampleFramebufferID);
            offscreenMultisampleFramebufferID = 0;
        }
        if (offscreenMultisampleColorBuffer != 0) {
            glDeleteRenderbuffers(1, &offscreenMultisampleColorBuffer);
            offscreenMultisampleColorBuffer = 0;
        }
        if (offscreenMultisampleDepthBuffer != 0) {
            glDeleteRenderbuffers(1, &offscreenMultisampleDepthBuffer);
            offscreenMultisampleDepthBuffer = 0;
        }
        if (offscreenDepthTexture != 0) {
            glDeleteTextures(1, &offscreenDepthTexture);
            offscreenDepthTexture = 0;
        }
    }
}

std::vector<helios::RGBcolor> Visualizer::readOffscreenPixels() const {
    makeContextCurrent("Visualizer::readOffscreenPixels");

    // Headless rendering draws into a multisampled framebuffer; resolve it into the single-sampled
    // color texture before reading, or the read returns the unrendered single-sampled attachment.
    resolveOffscreenMultisampleFramebuffer();

    // Read pixels from the offscreen framebuffer for printWindow functionality

    if (offscreenFramebufferID == 0) {
        helios_runtime_error("ERROR (Visualizer::readOffscreenPixels): No offscreen framebuffer available. "
                             "Ensure setupOffscreenFramebuffer() was called successfully in headless mode.");
    }

    // Validate framebuffer dimensions
    if (Wframebuffer == 0 || Hframebuffer == 0) {
        helios_runtime_error("ERROR (Visualizer::readOffscreenPixels): Invalid framebuffer dimensions (" + std::to_string(Wframebuffer) + "x" + std::to_string(Hframebuffer) +
                             "). This indicates the offscreen framebuffer was not properly initialized.");
    }

    // Check that we have a valid OpenGL context
    const char *gl_version = (const char *) glGetString(GL_VERSION);
    if (gl_version == nullptr) {
        helios_runtime_error("ERROR (Visualizer::readOffscreenPixels): Invalid OpenGL context. "
                             "This indicates OpenGL initialization failed or the context was lost.");
    }

    // Clear any existing OpenGL errors
    while (glGetError() != GL_NO_ERROR) {
    }

    // Bind the offscreen framebuffer
    glBindFramebuffer(GL_FRAMEBUFFER, offscreenFramebufferID);
    GLenum error = glGetError();
    if (error != GL_NO_ERROR) {
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        helios_runtime_error("ERROR (Visualizer::readOffscreenPixels): Failed to bind offscreen framebuffer (OpenGL error: " + std::to_string(error) + "). This indicates graphics driver issues or corrupted framebuffer.");
    }

    // Verify framebuffer is complete
    GLenum framebuffer_status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    if (framebuffer_status != GL_FRAMEBUFFER_COMPLETE) {
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        helios_runtime_error("ERROR (Visualizer::readOffscreenPixels): Framebuffer is not complete (status: " + std::to_string(framebuffer_status) + "). This indicates missing attachments or graphics driver incompatibility.");
    }

    // Calculate pixel data size with overflow protection
    const size_t pixel_count = static_cast<size_t>(Wframebuffer) * static_cast<size_t>(Hframebuffer);
    const size_t data_size = pixel_count * 3;

    // Check for potential overflow
    if (pixel_count > SIZE_MAX / 3 || data_size > SIZE_MAX / sizeof(unsigned char)) {
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        helios_runtime_error("ERROR (Visualizer::readOffscreenPixels): Framebuffer dimensions too large (" + std::to_string(Wframebuffer) + "x" + std::to_string(Hframebuffer) + "). This would cause memory allocation overflow.");
    }

    std::vector<helios::RGBcolor> pixels;
    try {
        // Read pixels from the color attachment
        std::vector<unsigned char> pixel_data(data_size);
        // pixel_data holds tightly packed rows; at the default pack alignment of 4, glReadPixels pads each GL_RGB row
        // to a multiple of 4 bytes and overruns the buffer when the width is not a multiple of 4.
        glPixelStorei(GL_PACK_ALIGNMENT, 1);
        glReadPixels(0, 0, static_cast<GLsizei>(Wframebuffer), static_cast<GLsizei>(Hframebuffer), GL_RGB, GL_UNSIGNED_BYTE, pixel_data.data());

        error = glGetError();
        if (error != GL_NO_ERROR) {
            glBindFramebuffer(GL_FRAMEBUFFER, 0);
            helios_runtime_error("ERROR (Visualizer::readOffscreenPixels): Failed to read pixels from framebuffer (OpenGL error: " + std::to_string(error) + "). This indicates graphics driver issues or framebuffer format problems.");
        }

        // Convert to RGBcolor format with bounds checking
        pixels.reserve(pixel_count);
        for (size_t i = 0; i + 2 < pixel_data.size(); i += 3) {
            float r = pixel_data[i] / 255.0f;
            float g = pixel_data[i + 1] / 255.0f;
            float b = pixel_data[i + 2] / 255.0f;
            pixels.emplace_back(make_RGBcolor(r, g, b));
        }
    } catch (const std::exception &e) {
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        helios_runtime_error("ERROR (Visualizer::readOffscreenPixels): Memory allocation or conversion failed: " + std::string(e.what()) + ". This may indicate insufficient memory or data corruption.");
    }

    // Restore default framebuffer
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    return pixels;
}

std::vector<helios::RGBAcolor> Visualizer::readOffscreenPixelsRGBA(bool read_alpha) const {
    makeContextCurrent("Visualizer::readOffscreenPixelsRGBA");

    // Headless rendering draws into a multisampled framebuffer; resolve it into the single-sampled
    // color texture before reading, or the read returns the unrendered single-sampled attachment.
    resolveOffscreenMultisampleFramebuffer();

    // Read pixels from the offscreen framebuffer for PNG output with optional transparency

    if (offscreenFramebufferID == 0) {
        helios_runtime_error("ERROR (Visualizer::readOffscreenPixelsRGBA): No offscreen framebuffer available. "
                             "Ensure setupOffscreenFramebuffer() was called successfully in headless mode.");
    }

    // Validate framebuffer dimensions
    if (Wframebuffer == 0 || Hframebuffer == 0) {
        helios_runtime_error("ERROR (Visualizer::readOffscreenPixelsRGBA): Invalid framebuffer dimensions (" + std::to_string(Wframebuffer) + "x" + std::to_string(Hframebuffer) +
                             "). This indicates the offscreen framebuffer was not properly initialized.");
    }

    // Check that we have a valid OpenGL context
    const char *gl_version = (const char *) glGetString(GL_VERSION);
    if (gl_version == nullptr) {
        helios_runtime_error("ERROR (Visualizer::readOffscreenPixelsRGBA): Invalid OpenGL context. "
                             "This indicates OpenGL initialization failed or the context was lost.");
    }

    // Clear any existing OpenGL errors
    while (glGetError() != GL_NO_ERROR) {
    }

    // Bind the offscreen framebuffer
    glBindFramebuffer(GL_FRAMEBUFFER, offscreenFramebufferID);
    GLenum error = glGetError();
    if (error != GL_NO_ERROR) {
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        helios_runtime_error("ERROR (Visualizer::readOffscreenPixelsRGBA): Failed to bind offscreen framebuffer (OpenGL error: " + std::to_string(error) + "). This indicates graphics driver issues or corrupted framebuffer.");
    }

    // Verify framebuffer is complete
    GLenum framebuffer_status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    if (framebuffer_status != GL_FRAMEBUFFER_COMPLETE) {
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        helios_runtime_error("ERROR (Visualizer::readOffscreenPixelsRGBA): Framebuffer is not complete (status: " + std::to_string(framebuffer_status) + "). This indicates missing attachments or graphics driver incompatibility.");
    }

    // Calculate pixel data size with overflow protection
    const size_t pixel_count = static_cast<size_t>(Wframebuffer) * static_cast<size_t>(Hframebuffer);
    const size_t channels = read_alpha ? 4 : 3;
    const size_t data_size = pixel_count * channels;

    // Check for potential overflow
    if (pixel_count > SIZE_MAX / 4 || data_size > SIZE_MAX / sizeof(unsigned char)) {
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        helios_runtime_error("ERROR (Visualizer::readOffscreenPixelsRGBA): Framebuffer dimensions too large (" + std::to_string(Wframebuffer) + "x" + std::to_string(Hframebuffer) + "). This would cause memory allocation overflow.");
    }

    std::vector<helios::RGBAcolor> pixels;
    try {
        // Read pixels from the color attachment
        std::vector<unsigned char> pixel_data(data_size);
        // pixel_data holds tightly packed rows; at the default pack alignment of 4, glReadPixels pads each GL_RGB row
        // to a multiple of 4 bytes and overruns the buffer when the width is not a multiple of 4.
        glPixelStorei(GL_PACK_ALIGNMENT, 1);
        if (read_alpha) {
            glReadPixels(0, 0, static_cast<GLsizei>(Wframebuffer), static_cast<GLsizei>(Hframebuffer), GL_RGBA, GL_UNSIGNED_BYTE, pixel_data.data());
        } else {
            glReadPixels(0, 0, static_cast<GLsizei>(Wframebuffer), static_cast<GLsizei>(Hframebuffer), GL_RGB, GL_UNSIGNED_BYTE, pixel_data.data());
        }

        error = glGetError();
        if (error != GL_NO_ERROR) {
            glBindFramebuffer(GL_FRAMEBUFFER, 0);
            helios_runtime_error("ERROR (Visualizer::readOffscreenPixelsRGBA): Failed to read pixels from framebuffer (OpenGL error: " + std::to_string(error) + "). This indicates graphics driver issues or framebuffer format problems.");
        }

        // Convert to RGBAcolor format with bounds checking (glReadPixels returns bottom-to-top, so we need to flip vertically)
        pixels.reserve(pixel_count);
        if (read_alpha) {
            for (int row = Hframebuffer - 1; row >= 0; row--) {
                for (size_t col = 0; col < Wframebuffer; col++) {
                    size_t byte_idx = (row * Wframebuffer + col) * 4;
                    float r = pixel_data[byte_idx] / 255.0f;
                    float g = pixel_data[byte_idx + 1] / 255.0f;
                    float b = pixel_data[byte_idx + 2] / 255.0f;
                    float a = pixel_data[byte_idx + 3] / 255.0f;
                    pixels.emplace_back(make_RGBAcolor(r, g, b, a));
                }
            }
        } else {
            for (int row = Hframebuffer - 1; row >= 0; row--) {
                for (size_t col = 0; col < Wframebuffer; col++) {
                    size_t byte_idx = (row * Wframebuffer + col) * 3;
                    float r = pixel_data[byte_idx] / 255.0f;
                    float g = pixel_data[byte_idx + 1] / 255.0f;
                    float b = pixel_data[byte_idx + 2] / 255.0f;
                    pixels.emplace_back(make_RGBAcolor(r, g, b, 1.0f));
                }
            }
        }
    } catch (const std::exception &e) {
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        helios_runtime_error("ERROR (Visualizer::readOffscreenPixelsRGBA): Memory allocation or conversion failed: " + std::string(e.what()) + ". This may indicate insufficient memory or data corruption.");
    }

    // Restore default framebuffer
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    return pixels;
}

void Visualizer::renderToOffscreenBuffer() {
    // Switch rendering target to offscreen framebuffer
    if (offscreenFramebufferID != 0) {
        glBindFramebuffer(GL_FRAMEBUFFER, offscreenFramebufferID);
        glViewport(0, 0, Wframebuffer, Hframebuffer);
    }
}

void Visualizer::initialize(uint window_width_pixels, uint window_height_pixels, int aliasing_samples, bool window_decorations, bool headless_mode) {
    // run_tests.sh --visbuildonly sets HELIOS_FORBID_OPENGL=1 while it runs the "no_opengl" test suite, whose tests must pass on
    // runners that cannot create an OpenGL context (the CI runners). Refusing before any OpenGL call turns a test wrongly placed in
    // that suite into a clear failure instead of a crash or hang inside the driver.
    const char *forbid_opengl = std::getenv("HELIOS_FORBID_OPENGL");
    if (forbid_opengl != nullptr && std::string(forbid_opengl) == "1") {
        helios_runtime_error("ERROR (Visualizer::initialize): A Visualizer was constructed while HELIOS_FORBID_OPENGL=1. run_tests.sh --visbuildonly sets this variable while it runs the "
                             "visualizer tests in the \"no_opengl\" test suite, which must not create an OpenGL context because the CI runners cannot provide one. Move the test out of that "
                             "suite, or unset HELIOS_FORBID_OPENGL.");
    }

    Wdisplay = window_width_pixels;
    Hdisplay = window_height_pixels;

    // Check environment variables for automatic headless mode detection
    const char *force_offscreen = std::getenv("HELIOS_FORCE_OFFSCREEN");
    const char *ci_env = std::getenv("CI");
    const char *display_env = std::getenv("DISPLAY");

    bool should_force_headless = false;
    if (force_offscreen != nullptr && std::string(force_offscreen) == "1") {
        should_force_headless = true;
    } else if (ci_env != nullptr && std::string(ci_env) == "true") {
        // In CI environment, check if we have a display
#if __linux__
        if (display_env == nullptr || std::strlen(display_env) == 0) {
            should_force_headless = true; // Linux CI without DISPLAY
        }
#elif __APPLE__ || _WIN32
        // On macOS and Windows CI, graphics might not be available
        should_force_headless = true; // Can be overridden by explicit headless=false
#endif
    }

    // Final headless determination: explicit parameter OR environment-forced
    headless = headless_mode || should_force_headless;

    shadow_buffer_size = make_uint2(4096, 4096);

    maximum_texture_size = make_uint2(2048, 2048);

    texArray = 0;
    texture_array_layers = 0;
    texture_array_layer_size = make_uint2(0, 0);
    textures_dirty = false;

    // Initialize offscreen rendering variables
    window = nullptr;
    egl_display = nullptr;
    egl_context = nullptr;
    offscreenFramebufferID = 0;
    offscreenColorTexture = 0;
    offscreenDepthTexture = 0;

    message_flag = true;

    frame_counter = 0;

    buffers_swapped_since_render = false;

    camera_FOV = 45;

    minimum_view_radius = 0.05f;

    context = nullptr;
    primitiveColorsNeedUpdate = false;
    colorbar_range_last_build = make_vec2(0, 0);

    isWatermarkVisible = true;
    watermark_ID = 0;

    navigation_gizmo_enabled = true;
    previous_camera_eye_location = make_vec3(0, 0, 0);
    previous_camera_lookat_center = make_vec3(0, 0, 0);
    navigation_gizmo_IDs.clear();
    hovered_gizmo_bubble = -1; // -1 = no hover

    background_is_transparent = false;
    watermark_was_visible_before_transparent = false;
    navigation_gizmo_was_enabled_before_image_display = false;
    background_rectangle_ID = 0;

    colorbar_flag = 0;

    colorbar_min = 0.f;
    colorbar_max = 0.f;
    colorbar_range_set = false;
    colorbar_integer_data = false;

    colorbar_title = "";
    colorbar_fontsize = 12;
    colorbar_fontcolor = RGB::black;

    colorbar_position = make_vec3(0.65, 0.1, 0.1);
    colorbar_size = make_vec2(0.15, 0.1);
    colorbar_intended_aspect_ratio = 1.5f; // width/height = 0.15/0.1
    colorbar_IDs.clear();

    point_width = 1;

    // Initialize point cloud culling settings
    point_culling_enabled = true;
    point_culling_threshold = 10000; // Enable culling for point clouds with 10K+ points
    point_max_render_distance = 0; // Auto-calculated based on scene size
    point_lod_factor = 10.0f; // Cull every 10th point in far regions

    // Initialize performance metrics
    points_total_count = 0;
    points_rendered_count = 0;
    last_culling_time_ms = 0;

    // Initialize OpenGL context for both regular and headless modes
    // Headless mode needs an offscreen context for geometry operations

    // Headless rendering prefers EGL, which binds straight to the GPU. GLFW's headless mode is a
    // hidden window, so it still needs X11 or Wayland -- and glfwInit() below fails outright when
    // neither is present, which is the normal state of a batch compute node. EGL is tried first so
    // that case works at all; when EGL is unavailable (non-Linux, or no EGL at build time) this is
    // a no-op and the GLFW path runs exactly as before.
    const bool egl_context_created = headless && createEGLContext();

    if (!egl_context_created) {

    // Initialize GLFW using reference counting
    // GLFW should be initialized once and kept alive to avoid macOS-specific issues
    // with rapid init/terminate cycles (pixel format caching, autorelease pool issues)
    if (glfw_reference_count == 0) {
#ifdef __APPLE__
        // GLFW's Cocoa backend changes the process working directory to the host bundle's
        // Contents/Resources during glfwInit() when this hint is left at its default of GLFW_TRUE.
        // It only does so when the host process has an application bundle, so a bare Helios binary
        // is unaffected, but anything .app-packaged -- notably a macOS framework-build Python
        // interpreter, whose real executable lives inside Python.app -- would have the working
        // directory moved out from under it. Helios resolves assets relative to the working
        // directory, so it must be left exactly as the caller set it.
        glfwInitHint(GLFW_COCOA_CHDIR_RESOURCES, GLFW_FALSE);
#endif
        if (!glfwInit()) {
            helios_runtime_error("ERROR (Visualizer::initialize): Failed to initialize GLFW");
        }
        // CRITICAL for macOS: Process events immediately after first init to drain autorelease pool
        glfwPollEvents();
    }
    glfw_reference_count++;

    // CRITICAL for macOS: Process any pending events before configuring new window
    // This ensures previous window destruction is fully processed
    glfwPollEvents();

    // Reset all GLFW window hints to defaults before configuring
    // This is critical when multiple Visualizer instances are created with different modes,
    // as hints like GLFW_DOUBLEBUFFER persist between glfwCreateWindow calls
    glfwDefaultWindowHints();

    glfwWindowHint(GLFW_SAMPLES, std::max(0, aliasing_samples)); // antialiasing
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3); // We want OpenGL 3.3
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
#if __APPLE__
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE); // To make MacOS happy; should not be needed
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE); // We don't want the old OpenGL
#endif

    if (headless) {
        // Create offscreen context for headless mode
        createOffscreenContext();
    } else {
        // Regular windowed mode
        glfwWindowHint(GLFW_VISIBLE, 0); // Initially hidden, will show later if needed

        if (!window_decorations) {
            glfwWindowHint(GLFW_DECORATED, GLFW_FALSE);
        }

        openWindow();
    }

#ifdef __APPLE__
    // GLFW makes the process a regular Cocoa application, with a Dock icon, when it creates its first window, although a headless Visualizer's window is never shown. A process using only headless
    // Visualizers is made an accessory application instead, which has no Dock icon or menu bar, and, having no visible window, does not take focus. (Not a prohibited application: macOS refuses to make
    // one regular again.) A windowed Visualizer makes it a regular application again, which a headless one created earlier would otherwise have left without an icon or a menu bar.
    if (headless) {
        if (glfw_windowed_visualizer_count == 0) {
            visualizer_macos::setActivationPolicy(visualizer_macos::ActivationPolicy::Accessory);
        }
    } else {
        glfw_windowed_visualizer_count++;
        visualizer_macos::setActivationPolicy(visualizer_macos::ActivationPolicy::Regular);
    }
#endif

    } // end of the GLFW context branch

    // Initialize GLEW - required for both headless and windowed modes
    glewExperimental = GL_TRUE; // Needed in core profile
    GLenum glew_result = glewInit();
    // GLEW loads the core OpenGL entry points first and only then queries the GLX extensions. On an
    // EGL context there is no GLX display to query, so it reports GLEW_ERROR_NO_GLX_DISPLAY even
    // though every function pointer this plug-in uses was resolved successfully (GLEW issue #172).
    // Accepted only on the EGL path: on a GLX context the same code would mean GLX really is broken.
    if (glew_result == GLEW_ERROR_NO_GLX_DISPLAY && egl_context != nullptr) {
        glew_result = GLEW_OK;
    }
    if (glew_result != GLEW_OK) {
        std::string error_msg = "ERROR (Visualizer::initialize): Failed to initialize GLEW. ";
        error_msg += "GLEW error " + std::to_string(glew_result) + ": " + std::string((const char *) glewGetErrorString(glew_result));
        error_msg += egl_context != nullptr ? " (EGL context)" : " (GLFW context)";

        if (headless) {
            error_msg += "\nIn headless mode, this usually indicates:";
            error_msg += "\n- Missing or incompatible OpenGL drivers";
            error_msg += "\n- Virtual display server not properly configured";
            error_msg += "\n- VirtualGL or Mesa software rendering issues";
            error_msg += "\nConsider setting LIBGL_ALWAYS_SOFTWARE=1 for software rendering";
        }

        helios_runtime_error(error_msg);
    }

    // Check for and handle the expected GL_INVALID_ENUM error from glewExperimental
    // This is a known issue with glewExperimental on some OpenGL implementations
    GLenum gl_error = glGetError();
    if (gl_error != GL_NO_ERROR && gl_error != GL_INVALID_ENUM) {
        std::string error_msg = "ERROR (Visualizer): Unexpected OpenGL error after GLEW initialization: ";
        error_msg += std::to_string(gl_error);
        if (headless) {
            error_msg += "\nThis indicates a serious OpenGL context or driver issue in headless mode.";
        }
        helios_runtime_error(error_msg);
    }

    // Validate basic OpenGL functionality after GLEW initialization
    const char *gl_version = (const char *) glGetString(GL_VERSION);
    const char *gl_vendor = (const char *) glGetString(GL_VENDOR);
    const char *gl_renderer = (const char *) glGetString(GL_RENDERER);

    if (gl_version == nullptr || gl_vendor == nullptr || gl_renderer == nullptr) {
        helios_runtime_error("ERROR (Visualizer::initialize): OpenGL context is not functional - unable to query basic GL information. "
                             "This indicates a fundamental issue with OpenGL context creation or driver compatibility.");
    }

    // In debug mode or verbose CI, log the OpenGL information
    if (headless && (std::getenv("CI") != nullptr || std::getenv("HELIOS_DEBUG") != nullptr)) {
        std::cout << "OpenGL Version: " << gl_version << std::endl;
        std::cout << "OpenGL Vendor: " << gl_vendor << std::endl;
        std::cout << "OpenGL Renderer: " << gl_renderer << std::endl;
    }

    // Test basic OpenGL operations that are required for visualizer functionality
    GLint max_texture_size;
    glGetIntegerv(GL_MAX_TEXTURE_SIZE, &max_texture_size);
    GLenum validation_error = glGetError();
    if (validation_error != GL_NO_ERROR) {
        helios_runtime_error("ERROR (Visualizer::initialize): Basic OpenGL query operations failed (error: " + std::to_string(validation_error) +
                             "). "
                             "This indicates the OpenGL context is not properly initialized or lacks required functionality.");
    }

    // Warn if texture size is unusually small (indicates software rendering or limited drivers)
    if (max_texture_size < 1024 && headless) {
        std::cerr << "WARNING (Visualizer::initialize): Maximum texture size is very small (" << max_texture_size << "x" << max_texture_size << "). This may indicate software rendering or limited driver support." << std::endl;
    }

    // Final verification that we don't have accumulated OpenGL errors
    if (!checkerrors()) {
        helios_runtime_error("ERROR (Visualizer::initialize): OpenGL context initialization failed after GLEW setup and validation. "
                             "This often occurs in headless CI environments without proper GPU drivers or display servers. "
                             "For headless operation, ensure proper virtual display or software rendering is configured.");
    }

    // Enable relevant parameters for both regular and headless modes

    glEnable(GL_DEPTH_TEST); // Enable depth test
    glDepthFunc(GL_LEQUAL); // Accept fragment if it closer to or equal to the camera than the former one (required for sky rendering)
    // glEnable(GL_DEPTH_CLAMP);

    antialiasing_sample_count = aliasing_samples;

    if (aliasing_samples <= 0) {
        glDisable(GL_MULTISAMPLE);
        glDisable(GL_MULTISAMPLE_ARB);
    } else {
        // Must be enabled explicitly. In windowed mode the GLFW window's default framebuffer is
        // multisampled and the driver rasterizes accordingly, but the headless offscreen framebuffer
        // is one this code creates itself, and without GL_MULTISAMPLE enabled the driver resolves
        // every sample of a pixel to the same value -- the multisampled attachments allocate their
        // samples correctly and the resolved image still comes out with hard, aliased edges.
        glEnable(GL_MULTISAMPLE);
    }

    if (aliasing_samples <= 1) {
        glDisable(GL_POLYGON_SMOOTH);
    } else {
        glEnable(GL_POLYGON_SMOOTH);
    }

    // glEnable(GL_TEXTURE0);
    //  glEnable(GL_TEXTURE_2D_ARRAY);
    //  glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_S, GL_REPEAT);
    //  glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_T, GL_REPEAT);

    // Check for OpenGL errors after basic setup
    if (!checkerrors()) {
        helios_runtime_error("ERROR (Visualizer::initialize): OpenGL context setup failed during basic parameter configuration. "
                             "This typically indicates graphics driver incompatibility or missing OpenGL support in the execution environment.");
    }

    // Initialize offscreen framebuffer for headless mode after OpenGL context is fully set up
    if (headless) {
        setupOffscreenFramebuffer();
    }

    // glEnable(GL_TEXTURE1);
    glEnable(GL_POLYGON_OFFSET_FILL);
    glPolygonOffset(1.0f, 1.0f);
    glDisable(GL_CULL_FACE);

    // Check for OpenGL errors after advanced setup
    if (!checkerrors()) {
        helios_runtime_error("ERROR (Visualizer::initialize): OpenGL context setup failed during advanced parameter configuration. "
                             "Verify that the graphics environment supports the required OpenGL version and features.");
    }

    // Initialize VBO's and texture buffers with comprehensive error checking
    constexpr size_t Ntypes = GeometryHandler::all_geometry_types.size();

    // Validate that we have a reasonable number of geometry types to prevent memory issues
    if (Ntypes == 0 || Ntypes > 1000) {
        helios_runtime_error("ERROR (Visualizer::initialize): Invalid number of geometry types (" + std::to_string(Ntypes) +
                             "). "
                             "This indicates a configuration issue with GeometryHandler.");
    }

    try {
        // per-vertex data with error checking after each allocation
        face_index_buffer.resize(Ntypes);
        vertex_buffer.resize(Ntypes);
        uv_buffer.resize(Ntypes);
        vertex_normal_buffer.resize(Ntypes);

        // -1 rather than 0, so that a buffer which is legitimately empty on the first upload is still
        // recognized as never having been uploaded and gets its glBufferData call.
        last_uploaded_buffer_sizes.assign(Ntypes, std::array<GLsizeiptr, 12>{});
        for (auto &sizes: last_uploaded_buffer_sizes) {
            sizes.fill(-1);
        }

        // Generate per-vertex buffers with immediate error checking
        glGenBuffers((GLsizei) face_index_buffer.size(), face_index_buffer.data());
        GLenum error = glGetError();
        if (error != GL_NO_ERROR) {
            helios_runtime_error("ERROR (Visualizer::initialize): Failed to generate face index buffers. OpenGL error: " + std::to_string(error));
        }

        glGenBuffers((GLsizei) vertex_buffer.size(), vertex_buffer.data());
        error = glGetError();
        if (error != GL_NO_ERROR) {
            helios_runtime_error("ERROR (Visualizer::initialize): Failed to generate vertex buffers. OpenGL error: " + std::to_string(error));
        }

        glGenBuffers((GLsizei) uv_buffer.size(), uv_buffer.data());
        error = glGetError();
        if (error != GL_NO_ERROR) {
            helios_runtime_error("ERROR (Visualizer::initialize): Failed to generate UV buffers. OpenGL error: " + std::to_string(error));
        }

        glGenBuffers((GLsizei) vertex_normal_buffer.size(), vertex_normal_buffer.data());
        error = glGetError();
        if (error != GL_NO_ERROR) {
            helios_runtime_error("ERROR (Visualizer::initialize): Failed to generate vertex normal buffers. OpenGL error: " + std::to_string(error));
        }

        // per-primitive data with error checking after each allocation
        color_buffer.resize(Ntypes);
        color_texture_object.resize(Ntypes);
        normal_buffer.resize(Ntypes);
        normal_texture_object.resize(Ntypes);
        texture_flag_buffer.resize(Ntypes);
        texture_flag_texture_object.resize(Ntypes);
        material_index_buffer.resize(Ntypes);
        material_index_texture_object.resize(Ntypes);
        texture_ID_buffer.resize(Ntypes);
        texture_ID_texture_object.resize(Ntypes);
        coordinate_flag_buffer.resize(Ntypes);
        coordinate_flag_texture_object.resize(Ntypes);
        hidden_flag_buffer.resize(Ntypes);
        hidden_flag_texture_object.resize(Ntypes);
        sky_geometry_flag_buffer.resize(Ntypes);
        sky_geometry_flag_texture_object.resize(Ntypes);

        // Generate per-primitive buffers and textures with comprehensive error checking
        glGenBuffers((GLsizei) color_buffer.size(), color_buffer.data());
        error = glGetError();
        if (error != GL_NO_ERROR) {
            helios_runtime_error("ERROR (Visualizer::initialize): Failed to generate color buffers. OpenGL error: " + std::to_string(error));
        }

        glGenTextures((GLsizei) color_texture_object.size(), color_texture_object.data());
        error = glGetError();
        if (error != GL_NO_ERROR) {
            helios_runtime_error("ERROR (Visualizer::initialize): Failed to generate color texture objects. OpenGL error: " + std::to_string(error));
        }

        glGenBuffers((GLsizei) normal_buffer.size(), normal_buffer.data());
        error = glGetError();
        if (error != GL_NO_ERROR) {
            helios_runtime_error("ERROR (Visualizer::initialize): Failed to generate normal buffers. OpenGL error: " + std::to_string(error));
        }

        glGenTextures((GLsizei) normal_texture_object.size(), normal_texture_object.data());
        error = glGetError();
        if (error != GL_NO_ERROR) {
            helios_runtime_error("ERROR (Visualizer::initialize): Failed to generate normal texture objects. OpenGL error: " + std::to_string(error));
        }

        glGenBuffers((GLsizei) texture_flag_buffer.size(), texture_flag_buffer.data());
        error = glGetError();
        if (error != GL_NO_ERROR) {
            helios_runtime_error("ERROR (Visualizer::initialize): Failed to generate texture flag buffers. OpenGL error: " + std::to_string(error));
        }

        glGenTextures((GLsizei) texture_flag_texture_object.size(), texture_flag_texture_object.data());
        error = glGetError();
        if (error != GL_NO_ERROR) {
            helios_runtime_error("ERROR (Visualizer::initialize): Failed to generate texture flag texture objects. OpenGL error: " + std::to_string(error));
        }

        glGenBuffers((GLsizei) material_index_buffer.size(), material_index_buffer.data());
        error = glGetError();
        if (error != GL_NO_ERROR) {
            helios_runtime_error("ERROR (Visualizer::initialize): Failed to generate material index buffers. OpenGL error: " + std::to_string(error));
        }

        glGenTextures((GLsizei) material_index_texture_object.size(), material_index_texture_object.data());
        error = glGetError();
        if (error != GL_NO_ERROR) {
            helios_runtime_error("ERROR (Visualizer::initialize): Failed to generate material index texture objects. OpenGL error: " + std::to_string(error));
        }

        glGenBuffers((GLsizei) texture_ID_buffer.size(), texture_ID_buffer.data());
        error = glGetError();
        if (error != GL_NO_ERROR) {
            helios_runtime_error("ERROR (Visualizer::initialize): Failed to generate texture ID buffers. OpenGL error: " + std::to_string(error));
        }

        glGenTextures((GLsizei) texture_ID_texture_object.size(), texture_ID_texture_object.data());
        error = glGetError();
        if (error != GL_NO_ERROR) {
            helios_runtime_error("ERROR (Visualizer::initialize): Failed to generate texture ID texture objects. OpenGL error: " + std::to_string(error));
        }

        glGenBuffers((GLsizei) coordinate_flag_buffer.size(), coordinate_flag_buffer.data());
        error = glGetError();
        if (error != GL_NO_ERROR) {
            helios_runtime_error("ERROR (Visualizer::initialize): Failed to generate coordinate flag buffers. OpenGL error: " + std::to_string(error));
        }

        glGenTextures((GLsizei) coordinate_flag_texture_object.size(), coordinate_flag_texture_object.data());
        error = glGetError();
        if (error != GL_NO_ERROR) {
            helios_runtime_error("ERROR (Visualizer::initialize): Failed to generate coordinate flag texture objects. OpenGL error: " + std::to_string(error));
        }

        glGenBuffers((GLsizei) hidden_flag_buffer.size(), hidden_flag_buffer.data());
        error = glGetError();
        if (error != GL_NO_ERROR) {
            helios_runtime_error("ERROR (Visualizer::initialize): Failed to generate hidden flag buffers. OpenGL error: " + std::to_string(error));
        }

        glGenTextures((GLsizei) hidden_flag_texture_object.size(), hidden_flag_texture_object.data());
        error = glGetError();
        if (error != GL_NO_ERROR) {
            helios_runtime_error("ERROR (Visualizer::initialize): Failed to generate hidden flag texture objects. OpenGL error: " + std::to_string(error));
        }

        glGenBuffers((GLsizei) sky_geometry_flag_buffer.size(), sky_geometry_flag_buffer.data());
        error = glGetError();
        if (error != GL_NO_ERROR) {
            helios_runtime_error("ERROR (Visualizer::initialize): Failed to generate sky geometry flag buffers. OpenGL error: " + std::to_string(error));
        }

        glGenTextures((GLsizei) sky_geometry_flag_texture_object.size(), sky_geometry_flag_texture_object.data());
        error = glGetError();
        if (error != GL_NO_ERROR) {
            helios_runtime_error("ERROR (Visualizer::initialize): Failed to generate sky geometry flag texture objects. OpenGL error: " + std::to_string(error));
        }

        // Generate UV rescaling buffers
        glGenBuffers(1, &uv_rescale_buffer);
        error = glGetError();
        if (error != GL_NO_ERROR) {
            helios_runtime_error("ERROR (Visualizer::initialize): Failed to generate UV rescale buffer. OpenGL error: " + std::to_string(error));
        }

        glGenTextures(1, &uv_rescale_texture_object);
        error = glGetError();
        if (error != GL_NO_ERROR) {
            helios_runtime_error("ERROR (Visualizer::initialize): Failed to generate UV rescale texture object. OpenGL error: " + std::to_string(error));
        }

    } catch (const std::exception &e) {
        helios_runtime_error("ERROR (Visualizer::initialize): Exception during buffer allocation: " + std::string(e.what()) + ". This may indicate insufficient memory or OpenGL driver issues.");
    }

    // Final verification that all buffer operations completed successfully
    if (!checkerrors()) {
        helios_runtime_error("ERROR (Visualizer::initialize): OpenGL buffer creation failed with accumulated errors. "
                             "This indicates insufficient graphics memory or unsupported buffer operations in the current OpenGL context.");
    }

    //~~~~~~~~~~~~~ Load the Shaders ~~~~~~~~~~~~~~~~~~~//

    std::string primaryVertShader = helios::resolvePluginAsset("visualizer", "shaders/primaryShader.vert").string();
    std::string primaryFragShader = helios::resolvePluginAsset("visualizer", "shaders/primaryShader.frag").string();
    std::string shadowVertShader = helios::resolvePluginAsset("visualizer", "shaders/shadow.vert").string();
    std::string shadowFragShader = helios::resolvePluginAsset("visualizer", "shaders/shadow.frag").string();
    std::string annotationFragShader = helios::resolvePluginAsset("visualizer", "shaders/annotation.frag").string();
    std::string lightSourceShadowVertShader = helios::resolvePluginAsset("visualizer", "shaders/lightSourceShadow.vert").string();
    std::string lightSourceShadowFragShader = helios::resolvePluginAsset("visualizer", "shaders/lightSourceShadow.frag").string();
    std::string depthPrepassFragShader = helios::resolvePluginAsset("visualizer", "shaders/depthPrepass.frag").string();
    std::string lineVertShader = helios::resolvePluginAsset("visualizer", "shaders/line.vert").string();
    std::string lineGeomShader = helios::resolvePluginAsset("visualizer", "shaders/line.geom").string();

    primaryShader.initialize(primaryVertShader.c_str(), primaryFragShader.c_str(), this);
    depthShader.initialize(shadowVertShader.c_str(), shadowFragShader.c_str(), this);
    annotationShader.initialize(shadowVertShader.c_str(), annotationFragShader.c_str(), this);
    lightSourceShadowShader.initialize(lightSourceShadowVertShader.c_str(), lightSourceShadowFragShader.c_str(), this);
    depthPrepassShader.initialize(primaryVertShader.c_str(), depthPrepassFragShader.c_str(), this);
    lineShader.initialize(lineVertShader.c_str(), primaryFragShader.c_str(), this, lineGeomShader.c_str());

    // Check for OpenGL errors after shader initialization
    if (!checkerrors()) {
        helios_runtime_error("ERROR (Visualizer::initialize): Shader initialization failed. "
                             "Verify that shader files are accessible and the OpenGL context supports the required shading language version.");
    }

    primaryShader.useShader();

    // Both samplers below are declared by the primary shader whether or not the features
    // behind them are used, and an unbound sampler is an incomplete one on every draw call.
    // They are therefore given valid, inert contents up front rather than left at texture 0.
    createShadowMapPlaceholderTexture();

    // The fragment shader reads the shadow maps of the light sources twice: on unit 14 with the depth comparison the texture itself is set up for, and on
    // unit 15 as plain depths. A sampler object bound to a unit takes the place of the settings of whatever texture is bound there, so this one stays on
    // unit 15 for the life of the Visualizer, over the placeholder as well as the real maps.
    glGenSamplers(1, &light_source_shadow_depth_sampler);
    glSamplerParameteri(light_source_shadow_depth_sampler, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glSamplerParameteri(light_source_shadow_depth_sampler, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glSamplerParameteri(light_source_shadow_depth_sampler, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glSamplerParameteri(light_source_shadow_depth_sampler, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glSamplerParameteri(light_source_shadow_depth_sampler, GL_TEXTURE_COMPARE_MODE, GL_NONE);
    glBindSampler(15, light_source_shadow_depth_sampler);
    glActiveTexture(GL_TEXTURE14);
    glBindTexture(GL_TEXTURE_2D_ARRAY, shadow_map_placeholder_texture);
    glActiveTexture(GL_TEXTURE15);
    glBindTexture(GL_TEXTURE_2D_ARRAY, shadow_map_placeholder_texture);
    glActiveTexture(GL_TEXTURE0);

    uploadPhongMaterialTable({});
    uploadNormalMapMaterialTable({});
    transferNormalMapData();

    // The shadow-map framebuffer is created lazily by createShadowFramebuffer() the first
    // time shadowed lighting is actually rendered, in both windowed and headless modes.
    if (headless) {
        // Set framebuffer dimensions for headless mode
        Wframebuffer = Wdisplay;
        Hframebuffer = Hdisplay;
    }

    // Initialize transformation matrices

    perspectiveTransformationMatrix = glm::mat4(1.f);

    customTransformationMatrix = glm::mat4(1.f);

    // Default values

    // Sent to the shader with the rest of the frame's state by uploadFrameUniforms()
    light_direction = make_vec3(1, 1, 1);
    light_direction.normalize();

    primaryLightingModel = Visualizer::LIGHTING_NONE;

    camera_lookat_center = make_vec3(0, 0, 0);
    camera_eye_location = camera_lookat_center + sphere2cart(make_SphericalCoord(2.f, 90.f * PI_F / 180.f, 0));

    backgroundColor = make_RGBcolor(0.4, 0.4, 0.4);

    // Default colormap is "hot"
    std::vector<RGBcolor> colormap_colors;
    std::vector<float> colormap_positions;
    Context::getColormapControlPoints("hot", colormap_colors, colormap_positions);
    colormap_current.set(colormap_colors, colormap_positions, 100, 0, 1);

    if (!headless) {
        glfwSetMouseButtonCallback((GLFWwindow *) window, mouseCallback);
        glfwSetCursorPosCallback((GLFWwindow *) window, cursorCallback);
        glfwSetScrollCallback((GLFWwindow *) window, scrollCallback);

        // Check for OpenGL errors after callback setup
        if (!checkerrors()) {
            helios_runtime_error("ERROR (Visualizer::initialize): Final OpenGL setup failed during callback configuration. "
                                 "The OpenGL context may be in an invalid state or missing required extensions.");
        }
    }

    // Set gradient background as the default background
    setBackgroundGradient();
}

Visualizer::~Visualizer() {
    // OpenGL object names belong to a context, and every context numbers its objects from 1. The deletions below must run in this
    // Visualizer's own context: run in whichever context happened to be current - another Visualizer's, after it was created or drew
    // - they deleted that Visualizer's framebuffers and buffers, and its next read-back failed. If the context cannot be made current
    // its objects are left to be released with the context itself, which is destroyed below.
    const bool own_context_current = tryMakeContextCurrent();

    if (own_context_current) {

    // Clean up the shadow-map framebuffer, which either mode may have created. The zero
    // checks cover the common case where shadowed lighting was never used.
    if (framebufferID != 0) {
        glDeleteFramebuffers(1, &framebufferID);
        framebufferID = 0;
    }
    if (depthTexture != 0) {
        glDeleteTextures(1, &depthTexture);
        depthTexture = 0;
    }
    if (shadow_map_placeholder_texture != 0) {
        glDeleteTextures(1, &shadow_map_placeholder_texture);
        shadow_map_placeholder_texture = 0;
    }

    // Clean up the depth-map framebuffer used by updateDepthBuffer()
    if (depthbufferFramebufferID != 0) {
        glDeleteFramebuffers(1, &depthbufferFramebufferID);
        depthbufferFramebufferID = 0;
    }
    if (depthbufferTexture != 0) {
        glDeleteTextures(1, &depthbufferTexture);
        depthbufferTexture = 0;
    }

    // Clean up the shadow maps of the light sources
    if (light_source_shadow_framebuffer != 0) {
        glDeleteFramebuffers(1, &light_source_shadow_framebuffer);
        light_source_shadow_framebuffer = 0;
    }
    if (light_source_shadow_texture != 0) {
        glDeleteTextures(1, &light_source_shadow_texture);
        light_source_shadow_texture = 0;
    }
    if (light_source_shadow_depth_sampler != 0) {
        glDeleteSamplers(1, &light_source_shadow_depth_sampler);
        light_source_shadow_depth_sampler = 0;
    }

    // Clean up the framebuffer used by the annotation pass
    if (annotationFramebufferID != 0) {
        glDeleteFramebuffers(1, &annotationFramebufferID);
        annotationFramebufferID = 0;
    }
    if (annotationIndexTexture != 0) {
        glDeleteTextures(1, &annotationIndexTexture);
        annotationIndexTexture = 0;
    }
    if (annotationDepthTexture != 0) {
        glDeleteTextures(1, &annotationDepthTexture);
        annotationDepthTexture = 0;
    }
    if (annotationDepthRenderbuffer != 0) {
        glDeleteRenderbuffers(1, &annotationDepthRenderbuffer);
        annotationDepthRenderbuffer = 0;
    }

    // Clean up offscreen rendering resources for headless mode
    if (headless) {
        cleanupOffscreenFramebuffer();
    }

    } // end of the framebuffer cleanup, which needs this Visualizer's context to be current

    // Clean up common OpenGL resources regardless of mode. The test is for a live OpenGL context,
    // which an EGL headless Visualizer has without ever owning a GLFW window.
    if (window != nullptr || egl_context != nullptr) {

        if (own_context_current) {
        glDeleteBuffers((GLsizei) face_index_buffer.size(), face_index_buffer.data());
        if (rectangle_element_buffer != 0) {
            glDeleteBuffers(1, &rectangle_element_buffer);
            rectangle_element_buffer = 0;
        }
        glDeleteBuffers((GLsizei) vertex_buffer.size(), vertex_buffer.data());
        glDeleteBuffers((GLsizei) uv_buffer.size(), uv_buffer.data());
        glDeleteBuffers((GLsizei) vertex_normal_buffer.size(), vertex_normal_buffer.data());
        glDeleteBuffers((GLsizei) material_index_buffer.size(), material_index_buffer.data());
        glDeleteTextures((GLsizei) material_index_texture_object.size(), material_index_texture_object.data());
        if (phong_material_table_buffer != 0) {
            glDeleteBuffers(1, &phong_material_table_buffer);
            phong_material_table_buffer = 0;
        }
        if (phong_material_table_texture != 0) {
            glDeleteTextures(1, &phong_material_table_texture);
            phong_material_table_texture = 0;
        }
        if (normal_map_material_table_buffer != 0) {
            glDeleteBuffers(1, &normal_map_material_table_buffer);
            normal_map_material_table_buffer = 0;
        }
        if (normal_map_material_table_texture != 0) {
            glDeleteTextures(1, &normal_map_material_table_texture);
            normal_map_material_table_texture = 0;
        }
        if (normal_map_array != 0) {
            glDeleteTextures(1, &normal_map_array);
            normal_map_array = 0;
        }

        glDeleteBuffers((GLsizei) color_buffer.size(), color_buffer.data());
        glDeleteTextures((GLsizei) color_texture_object.size(), color_texture_object.data());
        glDeleteBuffers((GLsizei) normal_buffer.size(), normal_buffer.data());
        glDeleteTextures((GLsizei) normal_texture_object.size(), normal_texture_object.data());
        glDeleteBuffers((GLsizei) texture_flag_buffer.size(), texture_flag_buffer.data());
        glDeleteTextures((GLsizei) texture_flag_texture_object.size(), texture_flag_texture_object.data());
        glDeleteBuffers((GLsizei) texture_ID_buffer.size(), texture_ID_buffer.data());
        glDeleteTextures((GLsizei) texture_ID_texture_object.size(), texture_ID_texture_object.data());
        glDeleteBuffers((GLsizei) coordinate_flag_buffer.size(), coordinate_flag_buffer.data());
        glDeleteTextures((GLsizei) coordinate_flag_texture_object.size(), coordinate_flag_texture_object.data());
        glDeleteBuffers((GLsizei) hidden_flag_buffer.size(), hidden_flag_buffer.data());
        glDeleteTextures((GLsizei) hidden_flag_texture_object.size(), hidden_flag_texture_object.data());
        glDeleteBuffers((GLsizei) sky_geometry_flag_buffer.size(), sky_geometry_flag_buffer.data());
        glDeleteTextures((GLsizei) sky_geometry_flag_texture_object.size(), sky_geometry_flag_texture_object.data());
        for (const uint index_buffer: {line_draw_list.index_buffer, point_draw_list.index_buffer}) {
            if (index_buffer != 0) {
                glDeleteBuffers(1, &index_buffer);
            }
        }

        // Clean up texture array and UV rescaling resources
        if (texArray != 0) {
            glDeleteTextures(1, &texArray);
        }
        if (glyph_sampler != 0) {
            glDeleteSamplers(1, &glyph_sampler);
            glyph_sampler = 0;
        }
        if (image_sampler != 0) {
            glDeleteSamplers(1, &image_sampler);
            image_sampler = 0;
        }
        glDeleteBuffers(1, &uv_rescale_buffer);
        glDeleteTextures(1, &uv_rescale_texture_object);
        } // end of the OpenGL object cleanup

        if (window != nullptr) {

        // CRITICAL for macOS: Process events to clean up window state before destroying
        // Without this, macOS Cocoa/NSGL backend leaves cached state that causes crashes
        // See: https://github.com/glfw/glfw/issues/1412, #1018, #721
#if __APPLE__
        // Block until all pending GPU work completes while the GL context is still
        // current. After glfwDestroyWindow the context is gone and glFinish is a no-op,
        // so this must happen first. Without it, in-flight Metal command buffers can
        // outlive the window and accumulate in the per-process pool, eventually
        // crashing later glReadPixels calls inside MTLResourceListPoolCreateResourceList.
        if (own_context_current) {
            glFinish();
        }
#endif
        glfwPollEvents();

        glfwDestroyWindow(scast<GLFWwindow *>(window));

        // CRITICAL for macOS: Process events again after destroying to drain autorelease pool
        // This ensures all macOS window resources are properly cleaned up
        glfwPollEvents();
#if __APPLE__
        // Give the Metal/CGL backend a moment to release the destroyed window's
        // command buffers before any subsequent Visualizer is constructed.
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        glfwPollEvents();
#endif

        if (!headless) {
            glfw_windowed_visualizer_count--;
        }

        // Decrement reference count and only terminate GLFW when last Visualizer is destroyed
        // Keeping GLFW initialized avoids macOS issues with pixel format caching and context reinitialization
        glfw_reference_count--;
        if (glfw_reference_count == 0) {
            glfwTerminate();
        }

        } // end of the GLFW-owned teardown

        destroyEGLContext();
    }
}

void Visualizer::enableMessages() {
    message_flag = true;
}

void Visualizer::disableMessages() {
    message_flag = false;
}

void Visualizer::setCameraPosition(const helios::vec3 &cameraPosition, const helios::vec3 &lookAt) {
    camera_eye_location = cameraPosition;
    camera_lookat_center = lookAt;
    camera_position_set_by_user = true;    // A moved camera changes what would be drawn. cameraHasChanged() cannot be relied on for this: the navigation gizmo consumes it.
    rendered_frame_is_current = false;
}

void Visualizer::setCameraPosition(const helios::SphericalCoord &cameraAngle, const helios::vec3 &lookAt) {
    camera_lookat_center = lookAt;
    camera_eye_location = camera_lookat_center + sphere2cart(cameraAngle);
    camera_position_set_by_user = true;    // A moved camera changes what would be drawn. cameraHasChanged() cannot be relied on for this: the navigation gizmo consumes it.
    rendered_frame_is_current = false;
}

void Visualizer::setCameraFieldOfView(float angle_FOV) {
    camera_FOV = angle_FOV;
    // The view angle changes what would be drawn, which rendered_frame_is_current must not survive;
    // cameraHasChanged() looks only at the eye and look-at points.
    rendered_frame_is_current = false;
}

void Visualizer::setCameraUpDirection(const helios::vec3 &up) {
    if (!std::isfinite(up.x) || !std::isfinite(up.y) || !std::isfinite(up.z) || up.magnitude() == 0.f) {
        helios_runtime_error("ERROR (Visualizer::setCameraUpDirection): the up direction must be a finite, non-zero vector; got (" + std::to_string(up.x) + ", " + std::to_string(up.y) + ", " + std::to_string(up.z) + ").");
    }
    camera_up_direction = up;
    camera_up_direction_set = true;
    rendered_frame_is_current = false;
}

void Visualizer::clearCameraUpDirection() {
    camera_up_direction_set = false;
    rendered_frame_is_current = false;
}

void Visualizer::setCameraPrincipalPoint(float column, float row) {
    if (!std::isfinite(column) || !std::isfinite(row)) {
        helios_runtime_error("ERROR (Visualizer::setCameraPrincipalPoint): the principal point must be finite; got (" + std::to_string(column) + ", " + std::to_string(row) + ").");
    }
    camera_principal_column = column;
    camera_principal_row = row;
    camera_principal_point_set = true;
    rendered_frame_is_current = false;
}

void Visualizer::setLightDirection(const helios::vec3 &direction) {
    rendered_frame_is_current = false; // changes what is drawn
    // Stored normalized: the shader scales the diffuse term by dot(normal,lightDirection), so the raw argument would scale shading by the caller's vector
    // magnitude. It is uploaded with the rest of the frame's state by uploadFrameUniforms(), not here, where the shader that draws the image may not be the
    // one in use.
    light_direction = direction / direction.magnitude();
}

helios::vec3 Visualizer::getLightDirection() const {
    return light_direction;
}

void Visualizer::setLightColor(const helios::RGBcolor &color) {
    rendered_frame_is_current = false; // changes what is drawn
    // No range validation is needed here: helios::RGBcolor clamps its components to [0,1] in its own constructor.
    light_color = color;
}

helios::RGBcolor Visualizer::getLightColor() const {
    return light_color;
}

void Visualizer::setLightingModel(LightingModel lightingmodel) {
    rendered_frame_is_current = false; // changes what is drawn
    primaryLightingModel = lightingmodel;
}

void Visualizer::setLightIntensityFactor(float lightintensityfactor) {
    rendered_frame_is_current = false; // changes what is drawn
    lightintensity = lightintensityfactor;
}

namespace {

    bool isFinite(const helios::vec3 &v) {
        return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
    }

    //! Text of a vector, for an error message
    template<typename VectorType>
    std::string vectorText(const VectorType &v) {
        std::ostringstream text;
        text << v;
        return text.str();
    }

    void validateLightSourcePosition(const helios::vec3 &position, const char *caller) {
        if (!isFinite(position)) {
            helios_runtime_error("ERROR (" + std::string(caller) + "): The position given for the light source, " + vectorText(position) + ", is not finite.");
        }
    }

    void validateLightSourceRotation(const helios::vec3 &rotation_rad, const char *caller) {
        if (!isFinite(rotation_rad)) {
            helios_runtime_error("ERROR (" + std::string(caller) + "): The rotation given for the light source, " + vectorText(rotation_rad) + ", is not finite. It is three angles in radians, about the x-, y- and z-axis.");
        }
    }

    void validateLightSourceRadius(float radius, const char *caller) {
        if (!(radius > 0.f) || !std::isfinite(radius)) {
            helios_runtime_error("ERROR (" + std::string(caller) + "): The radius of a light source must be positive and finite, but " + std::to_string(radius) + " was given.");
        }
    }

    void validateLightSourceSize(const helios::vec2 &size, const char *caller) {
        if (!(size.x > 0.f) || !(size.y > 0.f) || !std::isfinite(size.x) || !std::isfinite(size.y)) {
            helios_runtime_error("ERROR (" + std::string(caller) + "): Both side lengths of a rectangular light source must be positive and finite, but " + vectorText(size) + " was given.");
        }
    }

    const char *lightSourceTypeName(Visualizer::LightSourceType type) {
        switch (type) {
            case Visualizer::LIGHT_SOURCE_SPHERE:
                return "sphere";
            case Visualizer::LIGHT_SOURCE_RECTANGLE:
                return "rectangle";
            case Visualizer::LIGHT_SOURCE_DISK:
                return "disk";
        }
        helios_runtime_error("ERROR (Visualizer): Light source type " + std::to_string(static_cast<int>(type)) + " is not a Visualizer::LightSourceType.");
        return "";
    }

} // namespace

uint Visualizer::addLightSource(const LightSource &light_source, const char *caller) {
    if (light_sources.size() >= max_light_sources) {
        helios_runtime_error("ERROR (" + std::string(caller) + "): The Visualizer already has " + std::to_string(max_light_sources) +
                             " light sources, which is the most it can shade with. Remove one with Visualizer::deleteLightSource() before adding another.");
    }
    rendered_frame_is_current = false; // changes what is drawn
    const uint light_ID = next_light_source_ID++;
    light_sources.emplace(light_ID, light_source);
    return light_ID;
}

const Visualizer::LightSource &Visualizer::getLightSource(uint light_ID, const char *caller) const {
    const auto light_source = light_sources.find(light_ID);
    if (light_source == light_sources.end()) {
        helios_runtime_error("ERROR (" + std::string(caller) + "): Light source " + std::to_string(light_ID) + " does not exist. It was never added, or it has been deleted; Visualizer::getAllLightSourceIDs() lists the light sources that exist.");
    }
    return light_source->second;
}

Visualizer::LightSource &Visualizer::getLightSource(uint light_ID, const char *caller) {
    return const_cast<LightSource &>(static_cast<const Visualizer &>(*this).getLightSource(light_ID, caller));
}

uint Visualizer::addSphereLightSource(const helios::vec3 &position, float radius) {
    validateLightSourcePosition(position, "Visualizer::addSphereLightSource");
    validateLightSourceRadius(radius, "Visualizer::addSphereLightSource");
    LightSource light_source;
    light_source.type = LIGHT_SOURCE_SPHERE;
    light_source.position = position;
    light_source.radius = radius;
    return addLightSource(light_source, "Visualizer::addSphereLightSource");
}

uint Visualizer::addRectangleLightSource(const helios::vec3 &position, const helios::vec2 &size, const helios::vec3 &rotation_rad) {
    validateLightSourcePosition(position, "Visualizer::addRectangleLightSource");
    validateLightSourceSize(size, "Visualizer::addRectangleLightSource");
    validateLightSourceRotation(rotation_rad, "Visualizer::addRectangleLightSource");
    LightSource light_source;
    light_source.type = LIGHT_SOURCE_RECTANGLE;
    light_source.position = position;
    light_source.size = size;
    light_source.rotation = rotation_rad;
    return addLightSource(light_source, "Visualizer::addRectangleLightSource");
}

uint Visualizer::addDiskLightSource(const helios::vec3 &position, float radius, const helios::vec3 &rotation_rad) {
    validateLightSourcePosition(position, "Visualizer::addDiskLightSource");
    validateLightSourceRadius(radius, "Visualizer::addDiskLightSource");
    validateLightSourceRotation(rotation_rad, "Visualizer::addDiskLightSource");
    LightSource light_source;
    light_source.type = LIGHT_SOURCE_DISK;
    light_source.position = position;
    light_source.radius = radius;
    light_source.rotation = rotation_rad;
    return addLightSource(light_source, "Visualizer::addDiskLightSource");
}

void Visualizer::deleteLightSource(uint light_ID) {
    static_cast<void>(getLightSource(light_ID, "Visualizer::deleteLightSource"));
    rendered_frame_is_current = false; // changes what is drawn
    light_sources.erase(light_ID);
}

bool Visualizer::doesLightSourceExist(uint light_ID) const {
    return light_sources.find(light_ID) != light_sources.end();
}

std::vector<uint> Visualizer::getAllLightSourceIDs() const {
    std::vector<uint> light_IDs;
    light_IDs.reserve(light_sources.size());
    for (const auto &[light_ID, light_source]: light_sources) {
        light_IDs.push_back(light_ID);
    }
    return light_IDs;
}

Visualizer::LightSourceType Visualizer::getLightSourceType(uint light_ID) const {
    return getLightSource(light_ID, "Visualizer::getLightSourceType").type;
}

void Visualizer::setLightSourcePosition(uint light_ID, const helios::vec3 &position) {
    LightSource &light_source = getLightSource(light_ID, "Visualizer::setLightSourcePosition");
    validateLightSourcePosition(position, "Visualizer::setLightSourcePosition");
    rendered_frame_is_current = false; // changes what is drawn
    light_source.position = position;
    light_source.shape_revision++;
}

helios::vec3 Visualizer::getLightSourcePosition(uint light_ID) const {
    return getLightSource(light_ID, "Visualizer::getLightSourcePosition").position;
}

void Visualizer::setLightSourceRotation(uint light_ID, const helios::vec3 &rotation_rad) {
    LightSource &light_source = getLightSource(light_ID, "Visualizer::setLightSourceRotation");
    if (light_source.type == LIGHT_SOURCE_SPHERE) {
        helios_runtime_error("ERROR (Visualizer::setLightSourceRotation): Light source " + std::to_string(light_ID) + " is a sphere, which emits the same in every direction and has no rotation. Only rectangle and disk light sources can be rotated.");
    }
    validateLightSourceRotation(rotation_rad, "Visualizer::setLightSourceRotation");
    rendered_frame_is_current = false; // changes what is drawn
    light_source.rotation = rotation_rad;
    light_source.shape_revision++;
}

helios::vec3 Visualizer::getLightSourceRotation(uint light_ID) const {
    const LightSource &light_source = getLightSource(light_ID, "Visualizer::getLightSourceRotation");
    if (light_source.type == LIGHT_SOURCE_SPHERE) {
        helios_runtime_error("ERROR (Visualizer::getLightSourceRotation): Light source " + std::to_string(light_ID) + " is a sphere, which emits the same in every direction and has no rotation. Only rectangle and disk light sources have one.");
    }
    return light_source.rotation;
}

void Visualizer::setLightSourceRadius(uint light_ID, float radius) {
    LightSource &light_source = getLightSource(light_ID, "Visualizer::setLightSourceRadius");
    if (light_source.type == LIGHT_SOURCE_RECTANGLE) {
        helios_runtime_error("ERROR (Visualizer::setLightSourceRadius): Light source " + std::to_string(light_ID) + " is a rectangle, which has no radius. Set its side lengths with Visualizer::setLightSourceSize().");
    }
    validateLightSourceRadius(radius, "Visualizer::setLightSourceRadius");
    rendered_frame_is_current = false; // changes what is drawn
    light_source.radius = radius;
    light_source.shape_revision++;
}

float Visualizer::getLightSourceRadius(uint light_ID) const {
    const LightSource &light_source = getLightSource(light_ID, "Visualizer::getLightSourceRadius");
    if (light_source.type == LIGHT_SOURCE_RECTANGLE) {
        helios_runtime_error("ERROR (Visualizer::getLightSourceRadius): Light source " + std::to_string(light_ID) + " is a rectangle, which has no radius. Its side lengths are given by Visualizer::getLightSourceSize().");
    }
    return light_source.radius;
}

void Visualizer::setLightSourceSize(uint light_ID, const helios::vec2 &size) {
    LightSource &light_source = getLightSource(light_ID, "Visualizer::setLightSourceSize");
    if (light_source.type != LIGHT_SOURCE_RECTANGLE) {
        helios_runtime_error("ERROR (Visualizer::setLightSourceSize): Light source " + std::to_string(light_ID) + " is a " + lightSourceTypeName(light_source.type) + ", whose size is its radius. Set it with Visualizer::setLightSourceRadius().");
    }
    validateLightSourceSize(size, "Visualizer::setLightSourceSize");
    rendered_frame_is_current = false; // changes what is drawn
    light_source.size = size;
    light_source.shape_revision++;
}

helios::vec2 Visualizer::getLightSourceSize(uint light_ID) const {
    const LightSource &light_source = getLightSource(light_ID, "Visualizer::getLightSourceSize");
    if (light_source.type != LIGHT_SOURCE_RECTANGLE) {
        helios_runtime_error("ERROR (Visualizer::getLightSourceSize): Light source " + std::to_string(light_ID) + " is a " + lightSourceTypeName(light_source.type) + ", whose size is its radius. It is given by Visualizer::getLightSourceRadius().");
    }
    return light_source.size;
}

void Visualizer::setLightSourceColor(uint light_ID, const helios::RGBcolor &color) {
    LightSource &light_source = getLightSource(light_ID, "Visualizer::setLightSourceColor");
    rendered_frame_is_current = false; // changes what is drawn
    // No range validation is needed here: helios::RGBcolor clamps its components to [0,1] in its own constructor.
    light_source.color = color;
}

helios::RGBcolor Visualizer::getLightSourceColor(uint light_ID) const {
    return getLightSource(light_ID, "Visualizer::getLightSourceColor").color;
}

void Visualizer::setLightSourceIntensity(uint light_ID, float intensity) {
    LightSource &light_source = getLightSource(light_ID, "Visualizer::setLightSourceIntensity");
    if (!(intensity >= 0.f) || !std::isfinite(intensity)) {
        helios_runtime_error("ERROR (Visualizer::setLightSourceIntensity): The intensity of a light source must be finite and not negative, but " + std::to_string(intensity) + " was given. An intensity of 0 turns the light source off.");
    }
    rendered_frame_is_current = false; // changes what is drawn
    light_source.intensity = intensity;
}

float Visualizer::getLightSourceIntensity(uint light_ID) const {
    return getLightSource(light_ID, "Visualizer::getLightSourceIntensity").intensity;
}

void Visualizer::enableLightSource(uint light_ID) {
    LightSource &light_source = getLightSource(light_ID, "Visualizer::enableLightSource");
    rendered_frame_is_current = false; // changes what is drawn
    light_source.enabled = true;
}

void Visualizer::disableLightSource(uint light_ID) {
    LightSource &light_source = getLightSource(light_ID, "Visualizer::disableLightSource");
    rendered_frame_is_current = false; // changes what is drawn
    light_source.enabled = false;
}

bool Visualizer::isLightSourceEnabled(uint light_ID) const {
    return getLightSource(light_ID, "Visualizer::isLightSourceEnabled").enabled;
}

void Visualizer::enableLightSourceShadows(uint light_ID) {
    LightSource &light_source = getLightSource(light_ID, "Visualizer::enableLightSourceShadows");
    rendered_frame_is_current = false; // changes what is drawn
    light_source.casts_shadows = true;
}

void Visualizer::disableLightSourceShadows(uint light_ID) {
    LightSource &light_source = getLightSource(light_ID, "Visualizer::disableLightSourceShadows");
    rendered_frame_is_current = false; // changes what is drawn
    light_source.casts_shadows = false;
}

bool Visualizer::isLightSourceShadowEnabled(uint light_ID) const {
    return getLightSource(light_ID, "Visualizer::isLightSourceShadowEnabled").casts_shadows;
}

void Visualizer::setLightSourceShadowResolution(uint resolution) {
    makeContextCurrent("Visualizer::setLightSourceShadowResolution");
    GLint max_texture_size_supported = 0;
    glGetIntegerv(GL_MAX_TEXTURE_SIZE, &max_texture_size_supported);
    if (resolution < 16 || GLint(resolution) > max_texture_size_supported || max_texture_size_supported <= 0) {
        helios_runtime_error("ERROR (Visualizer::setLightSourceShadowResolution): A shadow resolution of " + std::to_string(resolution) + " was given, but it must be at least 16 and no more than " + std::to_string(max_texture_size_supported) +
                             ", the largest texture the graphics driver supports. The default is 1024.");
    }
    rendered_frame_is_current = false; // changes what is drawn
    light_source_shadow_resolution = resolution;
}

uint Visualizer::getLightSourceShadowResolution() const {
    return light_source_shadow_resolution;
}

void Visualizer::enableExactColorMode() {
    rendered_frame_is_current = false; // changes what is drawn
    colorboost = 1.f;
    // Tone mapping and sRGB encoding are non-linear transformations of the color channels, so they
    // would corrupt any data (e.g. object ID codes) carried through the framebuffer.
    linear_pipeline_enabled = false;
}

void Visualizer::disableExactColorMode() {
    rendered_frame_is_current = false; // changes what is drawn
    colorboost = 1.5f;
    // enableExactColorMode() turns the linear pipeline off; restore it so that the two calls are a
    // true round trip rather than silently leaving the renderer in a non-default state.
    linear_pipeline_enabled = true;
}

void Visualizer::enableLinearPipeline() {
    rendered_frame_is_current = false; // changes what is drawn
    linear_pipeline_enabled = true;
}

void Visualizer::disableLinearPipeline() {
    rendered_frame_is_current = false; // changes what is drawn
    linear_pipeline_enabled = false;
}

void Visualizer::setExposure(float a_exposure) {
    rendered_frame_is_current = false; // changes what is drawn
    if (a_exposure <= 0.f) {
        helios_runtime_error("ERROR (Visualizer::setExposure): Exposure must be positive, but a value of " + std::to_string(a_exposure) +
                             " was given. Exposure is a linear multiplier applied to radiance before tone mapping; use a value greater than 1 to brighten the image and less than 1 to darken it.");
    }
    exposure = a_exposure;
}

float Visualizer::getExposure() const {
    return exposure;
}

bool Visualizer::isLinearPipelineEnabled() const {
    return linear_pipeline_enabled;
}

namespace {

    //! Check the parameters of a Phong material, raising an error that names where they came from
    /**
     * The ranges of the roughness and refractive index are those of the radiation plug-in's specular surface layer, which reads the
     * same material data, so a material accepted here is accepted there.
     * \param[in] material Material parameters to check.
     * \param[in] caller Name of the calling function, for the error message.
     * \param[in] source Description of where the parameters were set, for the error message.
     */
    void validatePhongMaterial(const Visualizer::PhongMaterial &material, const std::string &caller, const std::string &source) {
        if (!(material.ambient >= 0.f) || !(material.diffuse >= 0.f)) {
            helios_runtime_error("ERROR (" + caller + "): " + source + " has a negative reflectance weight (ambient=" + std::to_string(material.ambient) + ", diffuse=" + std::to_string(material.diffuse) +
                                 "). A negative weight would subtract light from the scene.");
        }
        if (!(material.specular_roughness >= 0.05f && material.specular_roughness <= 1.f)) {
            helios_runtime_error("ERROR (" + caller + "): " + source + " has a specular_roughness of " + std::to_string(material.specular_roughness) +
                                 ", but it must be between 0.05 (glossy, a small bright highlight) and 1 (a broad, faint sheen). A Blinn-Phong exponent k corresponds roughly to a roughness of sqrt(2/(k+2)).");
        }
        if (!(material.specular_n >= 1.f && material.specular_n <= 3.f)) {
            helios_runtime_error("ERROR (" + caller + "): " + source + " has a specular_n (refractive index) of " + std::to_string(material.specular_n) +
                                 ", but it must be between 1 and 3. Typical surfaces have 1.3 to 1.6; a value of 1 removes the specular highlight.");
        }
    }

} // namespace

void Visualizer::setPhongMaterial(const PhongMaterial &material) {
    rendered_frame_is_current = false; // changes what is drawn
    validatePhongMaterial(material, "Visualizer::setPhongMaterial", "The material given");

    phong_material = material;
    phong_global_material_changed = true;
}

Visualizer::PhongMaterial Visualizer::getPhongMaterial() const {
    return phong_material;
}

void Visualizer::setAmbientColors(const helios::RGBcolor &sky_color, const helios::RGBcolor &ground_color) {
    rendered_frame_is_current = false; // changes what is drawn
    // No range validation is needed here: helios::RGBcolor clamps its components to [0,1] in its
    // own constructor, so an out-of-range ambient color cannot reach this function.
    ambient_sky_color = sky_color;
    ambient_ground_color = ground_color;
}

helios::RGBcolor Visualizer::getAmbientSkyColor() const {
    return ambient_sky_color;
}

helios::RGBcolor Visualizer::getAmbientGroundColor() const {
    return ambient_ground_color;
}

void Visualizer::enableSmoothShading() {
    rendered_frame_is_current = false; // changes what is drawn
    smooth_shading_enabled = true;
}

void Visualizer::disableSmoothShading() {
    rendered_frame_is_current = false; // changes what is drawn
    smooth_shading_enabled = false;
}

bool Visualizer::isSmoothShadingEnabled() const {
    return smooth_shading_enabled;
}

void Visualizer::enableDepthPrepass() {
    rendered_frame_is_current = false; // changes how the frame is drawn
    depth_prepass_enabled = true;
}

void Visualizer::disableDepthPrepass() {
    rendered_frame_is_current = false; // changes how the frame is drawn
    depth_prepass_enabled = false;
}

bool Visualizer::isDepthPrepassEnabled() const {
    return depth_prepass_enabled;
}

void Visualizer::enableNormalMaps() {
    rendered_frame_is_current = false; // changes what is drawn
    normal_maps_enabled = true;
}

void Visualizer::disableNormalMaps() {
    rendered_frame_is_current = false; // changes what is drawn
    normal_maps_enabled = false;
}

bool Visualizer::areNormalMapsEnabled() const {
    return normal_maps_enabled;
}

std::unordered_map<uint, int> Visualizer::buildPhongMaterialTable(const helios::Context *context, const std::set<uint> &referenced_material_IDs) {

    // Resolving Phong parameters is deliberately done here, once per distinct material, rather than
    // inside the per-primitive geometry loop. Context material data is keyed by std::string inside a
    // std::map, so each lookup is a tree walk with string comparisons; doing four of those per
    // primitive would add tens of millions of string comparisons to a multi-million-primitive scene
    // rebuild. Materials number in the tens, so the same work here is negligible.

    std::unordered_map<uint, int> material_ID_to_index;
    std::vector<GLfloat> table;
    // Normal-map layer of each table entry, and the decoded maps in layer order. A map shared by several materials (same file, kind, strength and flip) is one
    // decoded object in the Context's cache, and so takes one layer.
    std::vector<GLfloat> normal_map_table;
    std::vector<std::shared_ptr<const helios::NormalMapTexels>> layers;
    std::map<const helios::NormalMapTexels *, int> layer_of;

    for (uint materialID: referenced_material_IDs) {

        const helios::Material &material = context->getMaterial(materialID);

        // A material that specifies none of the four parameters is left out of the table entirely,
        // so its primitives keep an index of -1 and fall back to the global Phong material. One
        // with a normal map is kept regardless, since the table index is also how its primitives
        // find their map; it then carries the global parameters.
        // The Blinn-Phong highlight of earlier versions was set by these; they have no counterpart in the GGX highlight that would keep the material's appearance
        for (const char *legacy_label: {"phong_specular", "phong_shininess"}) {
            if (material.doesMaterialDataExist(legacy_label)) {
                helios_runtime_error("ERROR (Visualizer::buildPhongMaterialTable): Material '" + material.label + "' has '" + std::string(legacy_label) +
                                     "' data, which is no longer supported. The specular highlight is now a GGX microfacet lobe, set with the material data 'specular_roughness' (GGX roughness from 0.05 to 1; a "
                                     "Blinn-Phong exponent k corresponds roughly to sqrt(2/(k+2))) and 'specular_n' (refractive index from 1 to 3, default 1.5; 1 removes the highlight), the same data the "
                                     "radiation plug-in's specular surface layer uses. Remove the old data and set those instead.");
            }
        }

        const bool has_any = material.doesMaterialDataExist("phong_ambient") || material.doesMaterialDataExist("phong_diffuse") || material.doesMaterialDataExist("specular_roughness") || material.doesMaterialDataExist("specular_n");
        const bool has_normal_map = material.normal_map_kind != helios::NORMAL_MAP_NONE;
        if (!has_any && !has_normal_map) {
            continue;
        }

        int normal_map_layer = -1;
        if (has_normal_map) {
            std::shared_ptr<const helios::NormalMapTexels> texels = context->getMaterialNormalMapTexels(materialID);
            const auto existing = layer_of.find(texels.get());
            if (existing != layer_of.end()) {
                normal_map_layer = existing->second;
            } else {
                normal_map_layer = static_cast<int>(layers.size());
                layer_of[texels.get()] = normal_map_layer;
                layers.push_back(std::move(texels));
            }
        }

        // Parameters the material does not specify individually inherit the global value, so a
        // material can override only the specular lobe without having to restate the rest.
        PhongMaterial resolved = phong_material;
        if (material.doesMaterialDataExist("phong_ambient")) {
            material.getMaterialData("phong_ambient", resolved.ambient);
        }
        if (material.doesMaterialDataExist("phong_diffuse")) {
            material.getMaterialData("phong_diffuse", resolved.diffuse);
        }
        if (material.doesMaterialDataExist("specular_roughness")) {
            material.getMaterialData("specular_roughness", resolved.specular_roughness);
        }
        if (material.doesMaterialDataExist("specular_n")) {
            material.getMaterialData("specular_n", resolved.specular_n);
        }

        validatePhongMaterial(resolved, "Visualizer::buildPhongMaterialTable", "Material '" + material.label + "'");

        material_ID_to_index[materialID] = static_cast<int>(table.size() / 4);
        table.push_back(resolved.ambient);
        table.push_back(resolved.diffuse);
        table.push_back(resolved.specular_roughness);
        table.push_back(resolved.specular_n);
        normal_map_table.push_back(static_cast<GLfloat>(normal_map_layer));
    }

    phong_material_table_size = static_cast<GLint>(table.size() / 4);
    // Uploaded before the next draw rather than here, because building Context geometry must not need OpenGL (see prepareContextGeometry())
    if (table != phong_material_table_data || normal_map_table != normal_map_material_table_data || phong_material_table_buffer == 0) {
        phong_material_table_data = std::move(table);
        normal_map_material_table_data = std::move(normal_map_table);
        phong_material_table_upload_pending = true;
    }
    // The maps themselves are uploaded by transferBufferData(), which compares this list with what the GPU holds
    normal_map_layers = std::move(layers);

    return material_ID_to_index;
}

void Visualizer::uploadPhongMaterialTable(std::vector<GLfloat> table) {

    // The table is tiny (four floats per material), so it is uploaded whole rather than diffed.
    if (phong_material_table_buffer == 0) {
        glGenBuffers(1, &phong_material_table_buffer);
        glGenTextures(1, &phong_material_table_texture);
    }
    glBindBuffer(GL_TEXTURE_BUFFER, phong_material_table_buffer);
    // A zero-size buffer is not a valid texture buffer source, so an empty table is padded to one
    // unused entry. No primitive indexes into it: they all carry -1 and use the global material.
    if (table.empty()) {
        table.assign(4, 0.f);
    }
    glBufferData(GL_TEXTURE_BUFFER, GLsizeiptr(table.size() * sizeof(GLfloat)), table.data(), GL_STATIC_DRAW);
    glBindTexture(GL_TEXTURE_BUFFER, phong_material_table_texture);
    glTexBuffer(GL_TEXTURE_BUFFER, GL_RGBA32F, phong_material_table_buffer);
    glBindBuffer(GL_TEXTURE_BUFFER, 0);
    glBindTexture(GL_TEXTURE_BUFFER, 0);
}

void Visualizer::uploadNormalMapMaterialTable(std::vector<GLfloat> table) {
    if (normal_map_material_table_buffer == 0) {
        glGenBuffers(1, &normal_map_material_table_buffer);
        glGenTextures(1, &normal_map_material_table_texture);
    }
    glBindBuffer(GL_TEXTURE_BUFFER, normal_map_material_table_buffer);
    // As for the Phong table, an empty table is padded to one unused entry so that it is a valid texture buffer source
    if (table.empty()) {
        table.assign(1, -1.f);
    }
    glBufferData(GL_TEXTURE_BUFFER, GLsizeiptr(table.size() * sizeof(GLfloat)), table.data(), GL_STATIC_DRAW);
    glBindTexture(GL_TEXTURE_BUFFER, normal_map_material_table_texture);
    glTexBuffer(GL_TEXTURE_BUFFER, GL_R32F, normal_map_material_table_buffer);
    glBindBuffer(GL_TEXTURE_BUFFER, 0);
    glBindTexture(GL_TEXTURE_BUFFER, 0);
}

void Visualizer::removeBackgroundRectangle() {
    // Remove background rectangle if it exists
    if (background_rectangle_ID != 0) {
        geometry_handler.deleteGeometry(background_rectangle_ID);
        background_rectangle_ID = 0;
    }

    // Remove background sky geometry if it exists
    for (size_t id: background_sky_IDs) {
        geometry_handler.deleteGeometry(id);
    }
    background_sky_IDs.clear();
}

void Visualizer::setBackgroundColor(const helios::RGBcolor &color) {
    rendered_frame_is_current = false; // changes what is drawn
    backgroundColor = color;
    background_is_transparent = false;

    // Remove background rectangle if it exists
    removeBackgroundRectangle();

    // Restore watermark if it was visible before transparent background was enabled
    if (watermark_was_visible_before_transparent) {
        this->showWatermark();
        watermark_was_visible_before_transparent = false; // Reset the flag
    }
}

void Visualizer::setBackgroundGradient() {
    rendered_frame_is_current = false; // changes what is drawn
    background_is_transparent = false;

    // Remove any existing background rectangle
    removeBackgroundRectangle();

    // Create full-screen rectangle with gradient texture as background
    // Define rectangle vertices in normalized window coordinates
    std::vector<helios::vec3> vertices = {
            helios::make_vec3(0.f, 0.f, 0.99f), // Bottom-left
            helios::make_vec3(1.f, 0.f, 0.99f), // Bottom-right
            helios::make_vec3(1.f, 1.f, 0.99f), // Top-right
            helios::make_vec3(0.f, 1.f, 0.99f) // Top-left
    };

    // Use standard UV coordinates - gradient texture will stretch to fill window
    std::vector<helios::vec2> uvs = {
            helios::make_vec2(0.f, 0.f), // Bottom-left
            helios::make_vec2(1.f, 0.f), // Bottom-right
            helios::make_vec2(1.f, 1.f), // Top-right
            helios::make_vec2(0.f, 1.f) // Top-left
    };

    // Add the textured rectangle as background
    std::string texture_path = resolvePluginAsset("visualizer", "textures/gradient_background.jpg").string();
    background_rectangle_ID = addRectangleByVertices(vertices, texture_path.c_str(), uvs, COORDINATES_WINDOW_NORMALIZED);
}

void Visualizer::setBackgroundTransparent() {
    rendered_frame_is_current = false; // changes what is drawn
    background_is_transparent = true;

    // Save watermark visibility state before hiding it (so we can restore it if user switches back to solid color)
    watermark_was_visible_before_transparent = isWatermarkVisible;
    this->hideWatermark();

    // Remove any existing background rectangle
    removeBackgroundRectangle();

    // Create full-screen rectangle with checkerboard texture as background
    // Define rectangle vertices in normalized window coordinates
    std::vector<helios::vec3> vertices = {
            helios::make_vec3(0.f, 0.f, 0.99f), // Bottom-left
            helios::make_vec3(1.f, 0.f, 0.99f), // Bottom-right
            helios::make_vec3(1.f, 1.f, 0.99f), // Top-right
            helios::make_vec3(0.f, 1.f, 0.99f) // Top-left
    };

    // Calculate aspect ratio and adjust UV coordinates to maintain square checkerboard pattern
    float aspect_ratio = static_cast<float>(Wframebuffer) / static_cast<float>(Hframebuffer);
    std::vector<helios::vec2> uvs;
    if (aspect_ratio > 1.f) {
        // Window is wider than tall - stretch UV in x-direction
        uvs = {helios::make_vec2(0.f, 0.f), helios::make_vec2(aspect_ratio, 0.f), helios::make_vec2(aspect_ratio, 1.f), helios::make_vec2(0.f, 1.f)};
    } else {
        // Window is taller than wide - stretch UV in y-direction
        uvs = {helios::make_vec2(0.f, 0.f), helios::make_vec2(1.f, 0.f), helios::make_vec2(1.f, 1.f / aspect_ratio), helios::make_vec2(0.f, 1.f / aspect_ratio)};
    }

    // Add the textured rectangle as background
    std::string texture_path = resolvePluginAsset("visualizer", "textures/transparent.jpg").string();
    background_rectangle_ID = addRectangleByVertices(vertices, texture_path.c_str(), uvs, COORDINATES_WINDOW_NORMALIZED);
}

void Visualizer::setBackgroundImage(const char *texture_file) {
    rendered_frame_is_current = false; // changes what is drawn
    background_is_transparent = false;

    // Remove any existing background rectangle
    removeBackgroundRectangle();

    // Create full-screen rectangle with custom texture as background
    // Define rectangle vertices in normalized window coordinates
    std::vector<helios::vec3> vertices = {
            helios::make_vec3(0.f, 0.f, 0.99f), // Bottom-left
            helios::make_vec3(1.f, 0.f, 0.99f), // Bottom-right
            helios::make_vec3(1.f, 1.f, 0.99f), // Top-right
            helios::make_vec3(0.f, 1.f, 0.99f) // Top-left
    };

    // Use standard UV coordinates - texture will stretch to fill window
    std::vector<helios::vec2> uvs = {
            helios::make_vec2(0.f, 0.f), // Bottom-left
            helios::make_vec2(1.f, 0.f), // Bottom-right
            helios::make_vec2(1.f, 1.f), // Top-right
            helios::make_vec2(0.f, 1.f) // Top-left
    };

    // Add the textured rectangle as background
    background_rectangle_ID = addRectangleByVertices(vertices, texture_file, uvs, COORDINATES_WINDOW_NORMALIZED);

    // Restore watermark if it was visible before transparent background was enabled
    if (watermark_was_visible_before_transparent) {
        this->showWatermark();
        watermark_was_visible_before_transparent = false; // Reset the flag
    }
}

void Visualizer::setBackgroundSkyTexture(const char *texture_file, uint Ndivisions) {
    rendered_frame_is_current = false; // changes what is drawn
    using namespace helios;

    background_is_transparent = false;

    // Remove any existing background (rectangle or sky)
    removeBackgroundRectangle();

    // Use default sky texture if none specified
    std::string texture_path;
    if (texture_file == nullptr) {
        texture_path = resolvePluginAsset("visualizer", "textures/SkyDome_clouds.jpg").string();
    } else {
        texture_path = texture_file;
    }

    // Load the texture
    uint textureID = registerTextureImage(texture_path.c_str());

    // Create sky sphere geometry centered at origin
    // The shader will handle making it appear infinitely distant
    float radius = 1.0f; // Unit sphere - actual size doesn't matter due to shader transformations

    // Full sphere from nadir (-π/2) to zenith (+π/2)
    float thetaStart = -0.5f * M_PI;
    float dtheta = (0.5f * M_PI - thetaStart) / float(Ndivisions - 1);
    float dphi = 2.f * M_PI / float(Ndivisions - 1);

    vec3 center = make_vec3(0, 0, 0);

    // Reserve space for all triangles
    background_sky_IDs.reserve(2u * Ndivisions * Ndivisions);

    // Top cap
    for (int j = 0; j < scast<int>(Ndivisions - 1); j++) {
        vec3 cart = sphere2cart(make_SphericalCoord(1.f, 0.5f * M_PI, 0));
        vec3 v0 = center + radius * cart;
        cart = sphere2cart(make_SphericalCoord(1.f, 0.5f * M_PI - dtheta, float(j + 1) * dphi));
        vec3 v1 = center + radius * cart;
        cart = sphere2cart(make_SphericalCoord(1.f, 0.5f * M_PI - dtheta, float(j) * dphi));
        vec3 v2 = center + radius * cart;

        vec3 n0 = v0 - center;
        n0.normalize();
        vec3 n1 = v1 - center;
        n1.normalize();
        vec3 n2 = v2 - center;
        n2.normalize();

        vec2 uv0 = make_vec2(1.f - atan2f(sinf((float(j) + 0.5f) * dphi), -cosf((float(j) + 0.5f) * dphi)) / (2.f * M_PI) - 0.5f, n0.z * 0.5f + 0.5f);
        vec2 uv1 = make_vec2(1.f - atan2f(n1.x, -n1.y) / (2.f * M_PI) - 0.5f, n1.z * 0.5f + 0.5f);
        vec2 uv2 = make_vec2(1.f - atan2f(n2.x, -n2.y) / (2.f * M_PI) - 0.5f, n2.z * 0.5f + 0.5f);

        // Fix seam at wrap boundary
        if (j == scast<int>(Ndivisions - 2)) {
            uv2.x = 1;
        }

        std::vector<vec3> vertices = {v0, v1, v2};
        std::vector<vec2> uvs = {uv0, uv1, uv2};

        size_t UUID = geometry_handler.sampleUUID();
        geometry_handler.addGeometry(UUID, GeometryHandler::GEOMETRY_TYPE_TRIANGLE, vertices, make_RGBAcolor(1, 1, 1, 1), uvs, textureID, false, false, 1, true, false, true, 0);
        background_sky_IDs.push_back(UUID);
    }

    // Main body
    for (int i = 1; i < scast<int>(Ndivisions - 1); i++) {
        for (int j = 0; j < scast<int>(Ndivisions - 1); j++) {
            vec3 cart = sphere2cart(make_SphericalCoord(1.f, 0.5f * M_PI - float(i) * dtheta, float(j) * dphi));
            vec3 v0 = center + radius * cart;
            cart = sphere2cart(make_SphericalCoord(1.f, 0.5f * M_PI - float(i + 1) * dtheta, float(j) * dphi));
            vec3 v1 = center + radius * cart;
            cart = sphere2cart(make_SphericalCoord(1.f, 0.5f * M_PI - float(i) * dtheta, float(j + 1) * dphi));
            vec3 v2 = center + radius * cart;
            cart = sphere2cart(make_SphericalCoord(1.f, 0.5f * M_PI - float(i + 1) * dtheta, float(j + 1) * dphi));
            vec3 v3 = center + radius * cart;

            vec3 n0 = v0 - center;
            n0.normalize();
            vec3 n1 = v1 - center;
            n1.normalize();
            vec3 n2 = v2 - center;
            n2.normalize();
            vec3 n3 = v3 - center;
            n3.normalize();

            vec2 uv0 = make_vec2(1.f - atan2f(n0.x, -n0.y) / (2.f * M_PI) - 0.5f, n0.z * 0.5f + 0.5f);
            vec2 uv1 = make_vec2(1.f - atan2f(n1.x, -n1.y) / (2.f * M_PI) - 0.5f, n1.z * 0.5f + 0.5f);
            vec2 uv2 = make_vec2(1.f - atan2f(n2.x, -n2.y) / (2.f * M_PI) - 0.5f, n2.z * 0.5f + 0.5f);
            vec2 uv3 = make_vec2(1.f - atan2f(n3.x, -n3.y) / (2.f * M_PI) - 0.5f, n3.z * 0.5f + 0.5f);

            // Fix seam at wrap boundary
            if (j == scast<int>(Ndivisions - 2)) {
                uv2.x = 1;
                uv3.x = 1;
            }

            // First triangle
            {
                std::vector<vec3> vertices = {v0, v1, v2};
                std::vector<vec2> uvs = {uv0, uv1, uv2};
                size_t UUID = geometry_handler.sampleUUID();
                geometry_handler.addGeometry(UUID, GeometryHandler::GEOMETRY_TYPE_TRIANGLE, vertices, make_RGBAcolor(1, 1, 1, 1), uvs, textureID, false, false, 1, true, false, true, 0);
                background_sky_IDs.push_back(UUID);
            }

            // Second triangle
            {
                std::vector<vec3> vertices = {v2, v1, v3};
                std::vector<vec2> uvs = {uv2, uv1, uv3};
                size_t UUID = geometry_handler.sampleUUID();
                geometry_handler.addGeometry(UUID, GeometryHandler::GEOMETRY_TYPE_TRIANGLE, vertices, make_RGBAcolor(1, 1, 1, 1), uvs, textureID, false, false, 1, true, false, true, 0);
                background_sky_IDs.push_back(UUID);
            }
        }
    }

    // Restore watermark if it was visible before transparent background was enabled
    if (watermark_was_visible_before_transparent) {
        this->showWatermark();
        watermark_was_visible_before_transparent = false;
    }
}

void Visualizer::hideWatermark() {
    rendered_frame_is_current = false; // changes what is drawn
    isWatermarkVisible = false;
    if (watermark_ID != 0) {
        geometry_handler.deleteGeometry(watermark_ID);
        watermark_ID = 0;
    }
}

void Visualizer::showWatermark() {
    rendered_frame_is_current = false; // changes what is drawn
    isWatermarkVisible = true;
    updateWatermark();
}

void Visualizer::hideNavigationGizmo() {
    rendered_frame_is_current = false; // changes what is drawn
    navigation_gizmo_enabled = false;
    hovered_gizmo_bubble = -1; // Reset hover state
    if (!navigation_gizmo_IDs.empty()) {
        geometry_handler.deleteGeometry(navigation_gizmo_IDs);
        navigation_gizmo_IDs.clear();
    }
}

void Visualizer::showNavigationGizmo() {
    rendered_frame_is_current = false; // changes what is drawn
    navigation_gizmo_enabled = true;
    updateNavigationGizmo();
}

bool Visualizer::testGizmoBubbleHit(const helios::vec2 &normalized_pos, int bubble_index) const {
    if (!navigation_gizmo_enabled || navigation_gizmo_IDs.empty() || bubble_index < 0 || bubble_index > 2) {
        return false;
    }

    // Get the bubble vertices directly from geometry (in normalized window coordinates [0,1])
    // Bubbles are at indices 3, 4, 5 (after the 3 axis lines at 0, 1, 2)
    size_t bubble_id = navigation_gizmo_IDs[3 + bubble_index];
    std::vector<helios::vec3> vertices = getGeometryVertices(bubble_id);

    if (vertices.size() != 4) {
        return false;
    }

    // Calculate bounding box from vertices
    float min_x = std::min({vertices[0].x, vertices[1].x, vertices[2].x, vertices[3].x});
    float max_x = std::max({vertices[0].x, vertices[1].x, vertices[2].x, vertices[3].x});
    float min_y = std::min({vertices[0].y, vertices[1].y, vertices[2].y, vertices[3].y});
    float max_y = std::max({vertices[0].y, vertices[1].y, vertices[2].y, vertices[3].y});

    // Test if click position is within bubble bounds
    return (normalized_pos.x >= min_x && normalized_pos.x <= max_x && normalized_pos.y >= min_y && normalized_pos.y <= max_y);
}

void Visualizer::handleGizmoClick(double screen_x, double screen_y) {
    if (!navigation_gizmo_enabled) {
        return;
    }

    // Convert screen coordinates to normalized window coordinates (0 to 1)
    // Note: Screen Y is top-to-bottom, but normalized window Y is bottom-to-top
    float normalized_x = static_cast<float>(screen_x) / static_cast<float>(Wdisplay);
    float normalized_y = 1.0f - (static_cast<float>(screen_y) / static_cast<float>(Hdisplay));
    helios::vec2 normalized_pos = make_vec2(normalized_x, normalized_y);

    // Test each axis bubble for hit
    for (int axis = 0; axis < 3; axis++) {
        if (testGizmoBubbleHit(normalized_pos, axis)) {
            reorientCameraToAxis(axis);
            break; // Only process the first hit
        }
    }
}

void Visualizer::handleGizmoHover(double screen_x, double screen_y) {
    makeContextCurrent("Visualizer::handleGizmoHover");
    if (!navigation_gizmo_enabled) {
        return;
    }

    // Don't test for hover if geometry doesn't exist yet or is being updated
    // Expected size: 3 lines + 3 bubbles = 6 elements
    if (navigation_gizmo_IDs.size() != 6) {
        return;
    }

    // Convert screen coordinates to normalized window coordinates (0 to 1)
    // Note: Screen Y is top-to-bottom, but normalized window Y is bottom-to-top
    float normalized_x = static_cast<float>(screen_x) / static_cast<float>(Wdisplay);
    float normalized_y = 1.0f - (static_cast<float>(screen_y) / static_cast<float>(Hdisplay));
    helios::vec2 normalized_pos = make_vec2(normalized_x, normalized_y);

    // Test each axis bubble for hover
    int new_hovered_bubble = -1;
    for (int axis = 0; axis < 3; axis++) {
        if (testGizmoBubbleHit(normalized_pos, axis)) {
            new_hovered_bubble = axis;
            break; // Only process the first hit
        }
    }

    // Only update if hover state changed
    if (new_hovered_bubble != hovered_gizmo_bubble) {
        hovered_gizmo_bubble = new_hovered_bubble;
        updateNavigationGizmo();
        // Transfer updated geometry to GPU immediately
        transferBufferData();
    }
}

void Visualizer::reorientCameraToAxis(int axis_index) {
    if (axis_index < 0 || axis_index > 2) {
        return;
    }

    // Calculate current camera radius (distance from eye to lookat center)
    helios::SphericalCoord current_spherical = cart2sphere(camera_eye_location - camera_lookat_center);
    float radius = current_spherical.radius;

    // Define standard viewing angles for each axis
    // axis_index: 0 = X, 1 = Y, 2 = Z
    helios::SphericalCoord new_spherical;

    switch (axis_index) {
        case 0: // +X axis - swap azimuth with Y since azimuth=0 points along Y in Helios
            new_spherical = make_SphericalCoord(radius, 0.0f, 0.5f * M_PI);
            break;
        case 1: // +Y axis - swap azimuth with X since azimuth=0 points along Y in Helios
            new_spherical = make_SphericalCoord(radius, 0.0f, 0.0f);
            break;
        case 2: // +Z axis (top view)
            new_spherical = make_SphericalCoord(radius, 0.49f * M_PI, 0.0f); // Slightly below 90 degrees to avoid singularity
            break;
    }

    // Set the new camera position
    setCameraPosition(new_spherical, camera_lookat_center);
}

bool Visualizer::cameraHasChanged() const {
    constexpr float epsilon = 1e-6f;
    return (camera_eye_location - previous_camera_eye_location).magnitude() > epsilon || (camera_lookat_center - previous_camera_lookat_center).magnitude() > epsilon;
}

//! World up vector to use for a camera looking along a given direction
/**
 * glm::lookAt builds its basis from cross(forward, up), which is the zero vector when the two are
 * parallel; normalizing it yields NaN and the whole view matrix, and therefore every rendered
 * pixel, becomes NaN. A camera pointing straight down at the ground -- the standard overhead view
 * for a plant canopy -- hits this exactly, and rendered an empty frame with no diagnostic.
 *
 * Any up vector not parallel to the view direction gives a valid basis; the choice only fixes the
 * roll of the image. +z is kept wherever it works so that ordinary oblique views are unchanged,
 * and a near-vertical view falls back to +y, which puts world +y at the top of the frame.
 */
static glm::vec3 automaticCameraUpVector(const helios::vec3 &eye, const helios::vec3 &lookat) {
    const helios::vec3 forward = lookat - eye;
    const float length = forward.magnitude();
    if (length < 1e-9f) {
        return {0, 0, 1}; // degenerate camera; lookAt cannot be salvaged, leave the default
    }
    const float vertical_component = std::fabs(forward.z / length);
    return vertical_component > 0.999f ? glm::vec3(0, 1, 0) : glm::vec3(0, 0, 1);
}

glm::vec3 Visualizer::cameraUpVector() const {
    if (!camera_up_direction_set) {
        return automaticCameraUpVector(camera_eye_location, camera_lookat_center);
    }
    // A set up direction is the caller's statement of the camera's roll; a direction parallel to
    // the view gives no roll at all, and substituting the automatic one would draw a different image
    // than the one asked for.
    const helios::vec3 forward = camera_lookat_center - camera_eye_location;
    const float forward_length = forward.magnitude();
    const float up_length = camera_up_direction.magnitude();
    if (forward_length > 1e-9f && cross(forward, camera_up_direction).magnitude() <= 1e-6f * forward_length * up_length) {
        helios_runtime_error("ERROR (Visualizer): the camera up direction set by setCameraUpDirection() is parallel to the viewing direction, so it does not fix the camera's roll. Set an up direction perpendicular to the view, or call clearCameraUpDirection().");
    }
    return glm_vec3(camera_up_direction);
}

glm::vec2 Visualizer::principalPointOffsetNDC() const {
    if (!camera_principal_point_set || Wframebuffer == 0 || Hframebuffer == 0) {
        return {0.f, 0.f};
    }
    // Image rows count down from the top; normalized device y counts up from the bottom.
    return {2.f * camera_principal_column / float(Wframebuffer) - 1.f, 1.f - 2.f * camera_principal_row / float(Hframebuffer)};
}

float Visualizer::cameraNearPlane() const {
    float dist = glm::distance(glm_vec3(camera_lookat_center), glm_vec3(camera_eye_location));
    return std::max(0.1f, 0.05f * dist); // avoid 0
}

void Visualizer::updatePerspectiveTransformation() {
    cameraProjectionMatrix = glm::infinitePerspective(glm::radians(camera_FOV), float(Wframebuffer) / float(Hframebuffer), cameraNearPlane());
    // An off-centre principal point shifts the image without changing its scale: a point on the
    // optical axis must land at the principal point in normalized device coordinates. Clip x gains
    // a term in eye-space z, which is -depth, so after the perspective divide every point moves by
    // the same offset.
    const glm::vec2 principal_offset = principalPointOffsetNDC();
    cameraProjectionMatrix[2][0] -= principal_offset.x;
    cameraProjectionMatrix[2][1] -= principal_offset.y;
    cameraViewMatrix = glm::lookAt(glm_vec3(camera_eye_location), glm_vec3(camera_lookat_center), cameraUpVector());

    perspectiveTransformationMatrix = cameraProjectionMatrix * cameraViewMatrix;
}

void Visualizer::updateCustomTransformation(const glm::mat4 &matrix) {
    customTransformationMatrix = matrix;
}

void Visualizer::enableColorbar() {
    rendered_frame_is_current = false; // changes what is drawn
    colorbar_flag = 2;
}

void Visualizer::disableColorbar() {
    rendered_frame_is_current = false; // changes what is drawn
    if (!colorbar_IDs.empty()) {
        geometry_handler.deleteGeometry(colorbar_IDs);
        colorbar_IDs.clear();
    }
    colorbar_flag = 1;
}

void Visualizer::setColorbarPosition(vec3 position) {
    rendered_frame_is_current = false; // changes what is drawn
    if (position.x < 0 || position.x > 1 || position.y < 0 || position.y > 1 || position.z < -1 || position.z > 1) {
        helios_runtime_error("ERROR (Visualizer::setColorbarPosition): position is out of range.  Coordinates must be: 0<x<1, 0<y<1, -1<z<1.");
    }
    colorbar_position = position;
}

void Visualizer::setColorbarSize(vec2 size) {
    rendered_frame_is_current = false; // changes what is drawn
    if (size.x < 0 || size.x > 1 || size.y < 0 || size.y > 1) {
        helios_runtime_error("ERROR (Visualizer::setColorbarSize): Size must be greater than 0 and less than the window size (i.e., 1).");
    }
    colorbar_size = size;
    // Store the intended aspect ratio (width/height) to maintain proportions across window aspect ratios
    if (size.y > 0) {
        colorbar_intended_aspect_ratio = size.x / size.y;
    } else {
        colorbar_intended_aspect_ratio = 0.1f; // Default thin bar aspect ratio
    }
}

void Visualizer::setColorbarRange(float cmin, float cmax) {
    rendered_frame_is_current = false; // changes what is drawn
    // The validation must not depend on message_flag: gating it there meant an inverted range was
    // silently accepted whenever messages were disabled, and then fed into tick generation.
    if (cmin > cmax) {
        if (message_flag) {
            std::cerr << "WARNING (Visualizer::setColorbarRange): Maximum colorbar value must be greater than minimum value...Ignoring command." << std::endl;
        }
        return;
    }
    const bool range_changed = !colorbar_range_set || cmin != colorbar_min || cmax != colorbar_max;
    colorbar_min = cmin;
    colorbar_max = cmax;
    colorbar_range_set = true;
    // Only a different range changes the mapping from data value to color, and only then must every data-colored primitive
    // already on the GPU be recolored. Setting the range already in force - as a render loop commonly does every frame - must
    // not cost a pass over the displayed scene.
    if (range_changed) {
        primitiveColorsNeedUpdate = true;
    }
}

void Visualizer::setColorbarTicks(const std::vector<float> &ticks) {
    rendered_frame_is_current = false; // changes what is drawn
    // check that vector is not empty
    if (ticks.empty()) {
        helios_runtime_error("ERROR (Visualizer::setColorbarTicks): Colorbar ticks vector is empty.");
    }

    // Check that ticks are monotonically increasing
    for (size_t i = 1; i < ticks.size(); i++) {
        if (ticks.at(i) <= ticks.at(i - 1)) {
            helios_runtime_error("ERROR (Visualizer::setColorbarTicks): Colorbar ticks must be monotonically increasing.");
        }
    }

    // Expand the colorbar range to encompass any ticks that fall outside it, as documented. This
    // also moves the colormap limits, so it changes the colors the colorbar shows and not just its
    // labels - warn rather than doing it silently. Call setColorbarRange() afterwards to restore an
    // explicit range.
    const float lowest_tick = *std::min_element(ticks.begin(), ticks.end());
    const float highest_tick = *std::max_element(ticks.begin(), ticks.end());
    const bool range_expanded = (lowest_tick < colorbar_min) || (highest_tick > colorbar_max);

    colorbar_min = std::min(colorbar_min, lowest_tick);
    colorbar_max = std::max(colorbar_max, highest_tick);
    colorbar_range_set = true;

    if (range_expanded && message_flag) {
        std::cerr << "WARNING (Visualizer::setColorbarTicks): One or more tick values fall outside the colorbar range. The range was expanded to [" << colorbar_min << ", " << colorbar_max << "] to fit them, which also changes the colors shown. Call setColorbarRange() after setColorbarTicks() to keep an explicit range." << std::endl;
    }

    colorbar_ticks = ticks;
}

double Visualizer::niceNumber(double value, bool round) {
    // Handle special cases
    if (value == 0.0 || !std::isfinite(value)) {
        return value;
    }

    // Calculate the exponent (power of 10)
    double exp = std::floor(std::log10(std::fabs(value)));
    // Calculate the fraction (normalized value between 1 and 10)
    double frac = std::fabs(value) / std::pow(10.0, exp);
    double niceFrac;

    if (round) {
        // Round to nearest nice number
        if (frac < 1.5) {
            niceFrac = 1.0;
        } else if (frac < 3.0) {
            niceFrac = 2.0;
        } else if (frac < 7.0) {
            niceFrac = 5.0;
        } else {
            niceFrac = 10.0;
        }
    } else {
        // Round up to next nice number
        if (frac <= 1.0) {
            niceFrac = 1.0;
        } else if (frac <= 2.0) {
            niceFrac = 2.0;
        } else if (frac <= 5.0) {
            niceFrac = 5.0;
        } else {
            niceFrac = 10.0;
        }
    }

    // Restore the sign
    double result = niceFrac * std::pow(10.0, exp);
    return value < 0.0 ? -result : result;
}

std::string Visualizer::formatTickLabel(double value, double spacing, bool isIntegerData) {
    std::ostringstream oss;

    // Handle special values
    if (!std::isfinite(value)) {
        return "0";
    }

    // For integer data, always format as integer (unless very large)
    if (isIntegerData) {
        // Use scientific notation for very large integers to save space
        if (std::fabs(value) >= 10000) {
            oss << std::scientific << std::setprecision(0) << value;
            return oss.str();
        }
        oss << static_cast<int>(std::round(value));
        return oss.str();
    }

    // Determine if we should use scientific notation
    // Use scientific notation for large values (>=10000) or very small values
    bool useScientific = (std::fabs(value) >= 1e4 || (std::fabs(value) < 1e-3 && value != 0.0));

    // Decimal places needed to resolve the tick spacing. A non-finite or non-positive spacing has
    // no logarithm, so fall back to whatever the value itself needs.
    int decimalPlaces = 0;
    if (std::isfinite(spacing) && spacing > 0.0) {
        decimalPlaces = std::max(0, static_cast<int>(-std::floor(std::log10(std::fabs(spacing)))));
        decimalPlaces = std::min(decimalPlaces, 6);
    }

    if (useScientific) {
        oss << std::scientific << std::setprecision(decimalPlaces) << value;
    } else {
        // The spacing sets the baseline, but the value itself may carry more precision than that:
        // a tick of 2.5 with spacing 1.0 would otherwise print as "2", stating a different number
        // than the tick actually represents. Add places until the label round-trips, so labels are
        // rounded but never wrong.
        constexpr int max_decimal_places = 6;
        while (decimalPlaces < max_decimal_places) {
            const double rounding_scale = std::pow(10.0, decimalPlaces);
            if (std::fabs(std::round(value * rounding_scale) / rounding_scale - value) < 1e-9 * std::max(1.0, std::fabs(value))) {
                break;
            }
            decimalPlaces++;
        }

        oss << std::fixed << std::setprecision(decimalPlaces) << value;
    }

    return oss.str();
}

std::vector<float> Visualizer::generateNiceTicks(float dataMin, float dataMax, bool isIntegerData, int targetTicks) {
    std::vector<float> ticks;

    // Handle edge cases
    if (!std::isfinite(dataMin) || !std::isfinite(dataMax) || dataMax <= dataMin) {
        // Return default ticks
        ticks.push_back(dataMin);
        ticks.push_back(dataMax);
        return ticks;
    }

    // Handle zero or very small range
    double range = dataMax - dataMin;
    if (range < 1e-10) {
        ticks.push_back(dataMin);
        return ticks;
    }

    // Calculate nice range
    double niceRange = niceNumber(range / (targetTicks - 1), true);

    // For integer data, ensure spacing is at least 1
    if (isIntegerData && niceRange < 1.0) {
        niceRange = 1.0;
    }

    // Calculate nice bounds
    double graphMin = std::floor(dataMin / niceRange) * niceRange;
    double graphMax = std::ceil(dataMax / niceRange) * niceRange;

    // For integer data, round to integers
    if (isIntegerData) {
        graphMin = std::floor(graphMin);
        graphMax = std::ceil(graphMax);
        niceRange = std::max(1.0, niceRange);
    }

    // Generate tick positions
    // Use a small epsilon to handle floating-point precision issues
    double epsilon = niceRange * 0.5;
    for (double tick = graphMin; tick <= graphMax + epsilon; tick += niceRange) {
        double tickValue = tick;

        // For integer data, round to nearest integer
        if (isIntegerData) {
            tickValue = std::round(tick);
        }

        // Avoid duplicates due to floating-point precision
        if (ticks.empty() || std::fabs(tickValue - ticks.back()) > niceRange * 0.01) {
            ticks.push_back(static_cast<float>(tickValue));
        }
    }

    // Ensure we have at least 2 ticks
    if (ticks.size() < 2) {
        ticks.clear();
        ticks.push_back(dataMin);
        ticks.push_back(dataMax);
    }

    return ticks;
}

//! Step a "nice" spacing (1, 2, or 5 times a power of ten) down to the next finer one
/**
 * The progression is 5 -> 2 -> 1 -> 0.5, each step reducing the spacing by a factor of at least
 * two. Returns 0 for input that is not a usable positive spacing.
 */
static double nextFinerNiceSpacing(double spacing) {
    if (!(spacing > 0.0) || !std::isfinite(spacing)) {
        return 0.0;
    }

    // Decompose into mantissa (nominally 1, 2 or 5) and decade. The small offset keeps values that
    // are exactly a power of ten from landing on the wrong side of the floor.
    double decade = std::pow(10.0, std::floor(std::log10(spacing) + 1e-12));
    long mantissa = std::lround(spacing / decade);
    if (mantissa >= 10) { // guard against a log10 result that rounded the wrong way
        mantissa = 1;
        decade *= 10.0;
    }

    if (mantissa > 2) { // 5 -> 2
        return 2.0 * decade;
    } else if (mantissa > 1) { // 2 -> 1
        return 1.0 * decade;
    }
    return 0.5 * decade; // 1 -> 0.5
}

std::vector<float> Visualizer::generateColorbarTicks(float cmin, float cmax, bool isIntegerData, int targetTicks, double *tick_spacing_out) {
    // Bounds the refinement loop below. One step is always enough in practice (see the comment on
    // the loop); this only exists so that pathological input cannot spin.
    constexpr int max_refinement_iterations = 60;

    auto emit = [tick_spacing_out](std::vector<float> ticks, double spacing) {
        if (tick_spacing_out != nullptr) {
            *tick_spacing_out = spacing;
        }
        return ticks;
    };

    // Degenerate limits. This is called from the rendering path on every colorbar update, so it
    // degrades to a single tick rather than throwing, and never returns an empty vector - that
    // would leave the colorbar with no labels at all. A positive spacing is always reported
    // because formatTickLabel() takes its logarithm.
    if (!std::isfinite(cmin) || !std::isfinite(cmax)) {
        return emit({std::isfinite(cmin) ? cmin : 0.f}, 1.0);
    }

    const double range_min = cmin;
    const double range_max = cmax;
    const double range_width = range_max - range_min;
    if (!(range_width > 1e-10)) { // covers cmax <= cmin as well as a vanishingly narrow range
        return emit({cmin}, 1.0);
    }

    // Matches the tolerance addColorbarByCenter() uses to decide whether a tick sits on the bar.
    const double range_epsilon = 1e-4 * std::max(std::fabs(range_width), 1.0);
    const int tick_target = std::max(2, targetTicks);

    double spacing = niceNumber(range_width / double(tick_target - 1), true);
    if (!(spacing > 0.0) || !std::isfinite(spacing)) {
        spacing = range_width / double(tick_target - 1);
    }
    if (isIntegerData) {
        spacing = std::max(1.0, std::round(spacing));
    }

    // Walk to finer nice spacings until at least two multiples fall inside the range.
    //
    // The number of multiples of `spacing` within a range of width w is either floor(w/spacing) or
    // floor(w/spacing)+1, so two or more are guaranteed once spacing <= w/2. niceNumber() can
    // round its argument up by as much as ~1.43x, which puts the initial spacing as high as ~0.75w
    // - inside the band where only a single multiple may land, and precisely the case that made an
    // auto-ranged colorbar show one tick. Each refinement step divides the spacing by at least
    // two, taking it below w/2 and making the count unconditional, so this loop runs at most once
    // for any well-formed range.
    std::vector<float> ticks;
    for (int iteration = 0; iteration < max_refinement_iterations; iteration++) {
        const double first_multiple = std::ceil((range_min - range_epsilon) / spacing);
        const double last_multiple = std::floor((range_max + range_epsilon) / spacing);

        // The count guard keeps a denormal spacing from producing an unbounded loop below.
        if (last_multiple >= first_multiple && (last_multiple - first_multiple) < 1e6) {
            ticks.clear();
            ticks.reserve(size_t(last_multiple - first_multiple) + 1);
            for (double multiple = first_multiple; multiple <= last_multiple; multiple += 1.0) {
                // Accumulate in double and narrow once: at large magnitudes two adjacent multiples
                // can round to the same float, which would break strict monotonicity.
                const float tick_value = float(multiple * spacing);
                if (ticks.empty() || tick_value > ticks.back()) {
                    ticks.push_back(tick_value);
                }
            }
            if (ticks.size() >= 2) {
                return emit(ticks, spacing);
            }
        }

        if (isIntegerData && spacing <= 1.0) {
            break; // integer ticks cannot be spaced more finely than 1
        }
        double finer_spacing = nextFinerNiceSpacing(spacing);
        if (isIntegerData) {
            finer_spacing = std::max(1.0, std::floor(finer_spacing));
        }
        if (!(finer_spacing > 0.0) || !(finer_spacing < spacing) || !std::isfinite(finer_spacing)) {
            break; // must strictly decrease, otherwise this would not terminate
        }
        spacing = finer_spacing;
    }

    // No nice grid fits inside the range.
    if (isIntegerData) {
        // The range spans less than two integers. Returning the one integer it contains (or the
        // nearest one) is the honest answer - fractional ticks would contradict integer data.
        const double lowest_integer = std::ceil(range_min - range_epsilon);
        const double highest_integer = std::floor(range_max + range_epsilon);
        if (highest_integer >= lowest_integer) {
            return emit({float(lowest_integer)}, 1.0);
        }
        return emit({float(std::round(0.5 * (range_min + range_max)))}, 1.0);
    }

    // Fall back to the range endpoints. The reported spacing describes the gap between the values
    // actually returned, so labels are formatted with enough precision to tell them apart.
    const float low_tick = cmin;
    const float high_tick = cmax;
    if (high_tick > low_tick) {
        if (tick_target >= 3) {
            const float mid_tick = float(0.5 * (range_min + range_max));
            if (mid_tick > low_tick && high_tick > mid_tick) {
                return emit({low_tick, mid_tick, high_tick}, 0.5 * range_width);
            }
        }
        return emit({low_tick, high_tick}, range_width);
    }

    // cmin and cmax are not distinguishable as float, so no two-tick vector can be monotonic.
    return emit({low_tick}, std::max(range_width, 1e-10));
}

void Visualizer::setColorbarTitle(const char *title) {
    rendered_frame_is_current = false; // changes what is drawn
    colorbar_title = title;
}

void Visualizer::setColorbarFontSize(uint font_size) {
    rendered_frame_is_current = false; // changes what is drawn
    if (font_size <= 0) {
        helios_runtime_error("ERROR (Visualizer::setColorbarFontSize): Font size must be greater than zero.");
    }
    colorbar_fontsize = font_size;
}

void Visualizer::setColorbarFontColor(RGBcolor fontcolor) {
    rendered_frame_is_current = false; // changes what is drawn
    colorbar_fontcolor = fontcolor;
}

void Visualizer::setColormap(Ctable colormap_name) {
    rendered_frame_is_current = false; // changes what is drawn
    // The colormaps themselves are defined once in the Context, so they are identical to those used by Context::colorPrimitiveByDataPseudocolor()
    std::string context_colormap_name;
    if (colormap_name == COLORMAP_HOT) {
        context_colormap_name = "hot";
    } else if (colormap_name == COLORMAP_COOL) {
        context_colormap_name = "cool";
    } else if (colormap_name == COLORMAP_LAVA) {
        context_colormap_name = "lava";
    } else if (colormap_name == COLORMAP_RAINBOW) {
        context_colormap_name = "rainbow";
    } else if (colormap_name == COLORMAP_PARULA) {
        context_colormap_name = "parula";
    } else if (colormap_name == COLORMAP_GRAY) {
        context_colormap_name = "gray";
    } else if (colormap_name == COLORMAP_LINES) {
        context_colormap_name = "lines";
    } else if (colormap_name == COLORMAP_ALGAE) {
        context_colormap_name = "algae";
    } else if (colormap_name == COLORMAP_GREEN) {
        context_colormap_name = "green";
    } else if (colormap_name == COLORMAP_CUSTOM) {
        helios_runtime_error("ERROR (Visualizer::setColormap): Setting a custom colormap requires calling setColormap with additional arguments defining the colormap.");
    } else {
        helios_runtime_error("ERROR (Visualizer::setColormap): Invalid colormap.");
    }

    std::vector<RGBcolor> colors;
    std::vector<float> positions;
    Context::getColormapControlPoints(context_colormap_name, colors, positions);
    colormap_current.set(colors, positions, 100, 0, 1);
    // Every data-colored primitive already on display takes its color from the colormap.
    primitiveColorsNeedUpdate = true;
}

void Visualizer::setColormap(const std::vector<RGBcolor> &colors, const std::vector<float> &divisions) {
    rendered_frame_is_current = false; // changes what is drawn
    if (colors.size() != divisions.size()) {
        helios_runtime_error("ERROR (Visualizer::setColormap): The number of colors must be equal to the number of divisions.");
    }

    Colormap colormap_custom(colors, divisions, 100, 0, 1);

    colormap_current = colormap_custom;
    // Every data-colored primitive already on display takes its color from the colormap.
    primitiveColorsNeedUpdate = true;
}

Colormap Visualizer::getCurrentColormap() const {
    return colormap_current;
}

//! Depth, along the camera's viewing direction, of the farthest point of a box that lies inside the camera's view
/**
 * The view is the infinite pyramid of the camera's field of view, cut off at the near plane. The box and the view are both
 * convex, so the farthest point of their intersection is one of its vertices, each of which is a box corner inside the view,
 * a box edge crossing a side plane of the view, or an edge ray of the view crossing a face of the box.
 *
 * \return False if no part of the box lies inside the view, in which case far_depth is not set.
 */
static bool farthestDepthInView(const glm::vec3 &eye, const glm::vec3 &forward, const glm::vec3 &right, const glm::vec3 &up, float tan_half_fov_horizontal, float tan_half_fov_vertical, float near_depth,
                                const glm::vec3 &box_min, const glm::vec3 &box_max, float &far_depth) {
    const float tolerance = 1e-5f * std::max(1.f, glm::length(box_max - box_min) + glm::length(box_min - eye));

    auto isInView = [&](const glm::vec3 &point) {
        const glm::vec3 offset = point - eye;
        const float depth = glm::dot(offset, forward);
        return depth >= near_depth - tolerance && std::abs(glm::dot(offset, right)) <= depth * tan_half_fov_horizontal + tolerance &&
               std::abs(glm::dot(offset, up)) <= depth * tan_half_fov_vertical + tolerance;
    };
    auto isInBox = [&](const glm::vec3 &point) {
        for (int axis = 0; axis < 3; axis++) {
            if (point[axis] < box_min[axis] - tolerance || point[axis] > box_max[axis] + tolerance) {
                return false;
            }
        }
        return true;
    };

    bool found = false;
    far_depth = -std::numeric_limits<float>::infinity();
    auto consider = [&](const glm::vec3 &point) {
        if (isInView(point) && isInBox(point)) {
            far_depth = std::max(far_depth, glm::dot(point - eye, forward));
            found = true;
        }
    };

    std::array<glm::vec3, 8> corners;
    for (int c = 0; c < 8; c++) {
        corners[c] = glm::vec3((c & 1) ? box_max.x : box_min.x, (c & 2) ? box_max.y : box_min.y, (c & 4) ? box_max.z : box_min.z);
        consider(corners[c]);
    }

    // Box edges join corners differing in exactly one coordinate bit. Each side plane of the view is where a signed function vanishes.
    const std::array<std::pair<glm::vec3, float>, 4> side_planes = {std::make_pair(right, tan_half_fov_horizontal), std::make_pair(-right, tan_half_fov_horizontal), std::make_pair(up, tan_half_fov_vertical),
                                                                   std::make_pair(-up, tan_half_fov_vertical)};
    for (int c = 0; c < 8; c++) {
        for (int bit: {1, 2, 4}) {
            if (c & bit) {
                continue;
            }
            const glm::vec3 &a = corners[c];
            const glm::vec3 &b = corners[c | bit];
            for (const auto &[side, tan_half_fov]: side_planes) {
                const float value_a = glm::dot(a - eye, side) - tan_half_fov * glm::dot(a - eye, forward);
                const float value_b = glm::dot(b - eye, side) - tan_half_fov * glm::dot(b - eye, forward);
                if ((value_a < 0.f) != (value_b < 0.f)) {
                    consider(a + (b - a) * (value_a / (value_a - value_b)));
                }
            }
        }
    }

    // Edge rays of the view, each of depth 1 per unit of its parameter, against the six face planes of the box
    for (float sx: {-1.f, 1.f}) {
        for (float sy: {-1.f, 1.f}) {
            const glm::vec3 direction = forward + right * (sx * tan_half_fov_horizontal) + up * (sy * tan_half_fov_vertical);
            for (int axis = 0; axis < 3; axis++) {
                if (direction[axis] == 0.f) {
                    continue;
                }
                for (float face: {box_min[axis], box_max[axis]}) {
                    const float t = (face - eye[axis]) / direction[axis];
                    if (t > 0.f) {
                        consider(eye + direction * t);
                    }
                }
            }
        }
    }
    return found;
}

void Visualizer::updateShadowCasterBounds() {
    if (shadow_caster_bounds_dirty) {
        shadow_caster_bounds_valid = geometry_handler.getShadowCasterBoundingBox(shadow_caster_bounds_min, shadow_caster_bounds_max);
        shadow_caster_bounds_dirty = false;
    }
}

void Visualizer::computeShadowCascades() {

    updateShadowCasterBounds();

    shadow_cascade_far_depths.fill(0.f);
    if (!shadow_caster_bounds_valid) {
        return; // nothing can cast a shadow
    }

    const std::array<glm::vec3, 8> caster_corners = {
            glm::vec3(shadow_caster_bounds_min.x, shadow_caster_bounds_min.y, shadow_caster_bounds_min.z), glm::vec3(shadow_caster_bounds_max.x, shadow_caster_bounds_min.y, shadow_caster_bounds_min.z),
            glm::vec3(shadow_caster_bounds_min.x, shadow_caster_bounds_max.y, shadow_caster_bounds_min.z), glm::vec3(shadow_caster_bounds_max.x, shadow_caster_bounds_max.y, shadow_caster_bounds_min.z),
            glm::vec3(shadow_caster_bounds_min.x, shadow_caster_bounds_min.y, shadow_caster_bounds_max.z), glm::vec3(shadow_caster_bounds_max.x, shadow_caster_bounds_min.y, shadow_caster_bounds_max.z),
            glm::vec3(shadow_caster_bounds_min.x, shadow_caster_bounds_max.y, shadow_caster_bounds_max.z), glm::vec3(shadow_caster_bounds_max.x, shadow_caster_bounds_max.y, shadow_caster_bounds_max.z)};

    // Camera basis, matching the view matrix built in updatePerspectiveTransformation()
    const glm::vec3 eye = glm_vec3(camera_eye_location);
    const glm::vec3 forward = glm::normalize(glm_vec3(camera_lookat_center) - eye);
    const glm::vec3 right = glm::normalize(glm::cross(forward, cameraUpVector()));
    const glm::vec3 up = glm::cross(right, forward);
    // An off-centre principal point makes the frustum asymmetric. The search below takes a symmetric
    // one, so it is widened to contain the shifted frustum: the cascades may then reach a little
    // farther than needed, never short of what is visible.
    const glm::vec2 principal_offset = principalPointOffsetNDC();
    const float tan_half_fov_vertical = std::tan(glm::radians(camera_FOV) * 0.5f) * (1.f + std::fabs(principal_offset.y));
    const float tan_half_fov_horizontal = std::tan(glm::radians(camera_FOV) * 0.5f) * float(Wframebuffer) / float(Hframebuffer) * (1.f + std::fabs(principal_offset.x));

    // The cascades span from the near plane to the farthest point of the shadow casters' bounds that is
    // in view. Nothing beyond that is visible to receive a shadow, so no fixed distance limits shadowing,
    // and bounds outside the field of view (e.g. a large ground plane's far corners) do not stretch the
    // cascades.
    const float near_depth = cameraNearPlane();
    float far_depth;
    if (!farthestDepthInView(eye, forward, right, up, tan_half_fov_horizontal, tan_half_fov_vertical, near_depth, glm_vec3(shadow_caster_bounds_min), glm_vec3(shadow_caster_bounds_max), far_depth) ||
        far_depth <= near_depth) {
        return; // no shadow-casting geometry is in view
    }

    // "Practical" split scheme (Zhang et al. 2006): a blend of logarithmic splits, which give each
    // cascade the same texel-to-pixel ratio, and uniform splits, which stop the far cascades from
    // becoming very long and thin. The weight leans strongly logarithmic: when the view reaches far
    // (e.g. to a distant edge of a ground plane), even a modest uniform share pushes the first split
    // out by a fixed fraction of that distance and coarsens the shadows on nearby surfaces.
    constexpr float logarithmic_split_weight = 0.9f;
    std::array<float, shadow_cascade_count + 1> split_depths{};
    split_depths[0] = near_depth;
    for (int i = 1; i <= shadow_cascade_count; i++) {
        const float fraction = float(i) / float(shadow_cascade_count);
        const float logarithmic_split = near_depth * std::pow(far_depth / near_depth, fraction);
        const float uniform_split = near_depth + (far_depth - near_depth) * fraction;
        split_depths[i] = logarithmic_split_weight * logarithmic_split + (1.f - logarithmic_split_weight) * uniform_split;
    }

    // Light view, rotation only, looking along the direction the light travels
    const glm::vec3 toward_light = glm::normalize(glm_vec3(light_direction));
    glm::vec3 light_up(0.0f, 1.0f, 0.0f);
    if (std::abs(glm::dot(light_up, toward_light)) > 0.9f) {
        light_up = glm::vec3(1, 0, 0);
    }
    const glm::mat4 light_view = glm::lookAt(glm::vec3(0.f), -toward_light, light_up);

    // Light-space depth of the shadow caster nearest the light. Light space looks down -z, so
    // larger z is nearer the light.
    float caster_z_nearest_light = -std::numeric_limits<float>::infinity();
    for (const glm::vec3 &corner: caster_corners) {
        caster_z_nearest_light = std::max(caster_z_nearest_light, (light_view * glm::vec4(corner, 1.f)).z);
    }

    const float resolution = float(shadow_buffer_size.x);
    const glm::mat4 texture_space_bias(0.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.5f, 0.0f, 0.5f, 0.5f, 0.5f, 1.0f);

    for (int i = 0; i < shadow_cascade_count; i++) {

        // Corners of this cascade's slice of the view, and the sphere around them
        std::array<glm::vec3, 8> slice_corners;
        int corner_index = 0;
        for (float depth: {split_depths[i], split_depths[i + 1]}) {
            const glm::vec3 slice_center = eye + forward * depth;
            for (float sx: {-1.f, 1.f}) {
                for (float sy: {-1.f, 1.f}) {
                    slice_corners[corner_index++] = slice_center + right * (sx * depth * tan_half_fov_horizontal) + up * (sy * depth * tan_half_fov_vertical);
                }
            }
        }
        glm::vec3 sphere_center(0.f);
        for (const glm::vec3 &corner: slice_corners) {
            sphere_center += corner;
        }
        sphere_center /= 8.f;
        float sphere_radius = 0.f;
        for (const glm::vec3 &corner: slice_corners) {
            sphere_radius = std::max(sphere_radius, glm::distance(corner, sphere_center));
        }

        // Quantize the radius upward to one of 16 steps per power of two, so that the box size - and
        // therefore the texel size - stays fixed while the camera moves and the far depth drifts.
        const float radius_step = std::exp2(std::floor(std::log2(sphere_radius))) / 16.f;
        sphere_radius = std::ceil(sphere_radius / radius_step) * radius_step;

        // Snap the box center to whole texels in light space, so the texel grid is fixed in the world
        // and shadow edges do not shimmer as the camera translates.
        const float texel_size = 2.f * sphere_radius / resolution;
        glm::vec3 center_light = glm::vec3(light_view * glm::vec4(sphere_center, 1.f));
        center_light.x = std::floor(center_light.x / texel_size) * texel_size;
        center_light.y = std::floor(center_light.y / texel_size) * texel_size;

        // The depth range runs from the far side of the slice's sphere toward the light far enough to
        // include every caster, so geometry outside the view can still shadow what is inside it.
        const float depth_margin = 2.f * texel_size;
        const float z_nearest_light = std::max(caster_z_nearest_light, center_light.z + sphere_radius) + depth_margin;
        const float z_farthest_from_light = center_light.z - sphere_radius - depth_margin;

        const glm::mat4 light_projection = glm::ortho(center_light.x - sphere_radius, center_light.x + sphere_radius, center_light.y - sphere_radius, center_light.y + sphere_radius, -z_nearest_light, -z_farthest_from_light);

        shadow_cascade_light_matrices[i] = light_projection * light_view;
        shadow_cascade_lookup_matrices[i] = texture_space_bias * shadow_cascade_light_matrices[i];
        shadow_cascade_far_depths[i] = split_depths[i + 1];
        shadow_cascade_texel_sizes[i] = texel_size;
    }
}

//! Digest of a texture's pixel bytes, used to recognize a texture that is already registered
/**
 * The resolution and channel count are folded in alongside the bytes so that two textures agreeing
 * only by coincidence of content length do not collide. A collision would display the wrong image,
 * so callers additionally verify the resolution before reusing an ID.
 *
 * \param[in] data Pixel bytes of the texture.
 * \param[in] resolution Resolution of the texture in texels.
 * \param[in] num_channels Number of channels in the pixel data.
 * \return Hexadecimal digest of the texture contents.
 */
static std::string hashTextureContent(const std::vector<unsigned char> &data, const helios::uint2 &resolution, unsigned char num_channels) {

    // FNV-1a over the pixel bytes. The digest only has to distinguish textures that are actually
    // registered together - a colorbar's alphabet, a scene's leaf images - so 64 bits is ample, and
    // a false match is caught by the resolution check at the call site.
    uint64_t hash = 14695981039346656037ULL;
    constexpr uint64_t prime = 1099511628211ULL;
    for (unsigned char byte: data) {
        hash = (hash ^ byte) * prime;
    }
    for (uint dimension: {resolution.x, resolution.y, static_cast<uint>(num_channels)}) {
        hash = (hash ^ dimension) * prime;
    }

    std::ostringstream digest;
    digest << std::hex << hash;
    return digest.str();
}

Visualizer::Texture::Texture(const std::string &texture_file, uint textureID, const helios::uint2 &maximum_texture_size, bool loadalphaonly) : texture_file(texture_file), glyph(), textureID(textureID) {
#ifdef HELIOS_DEBUG
    if (loadalphaonly) {
        assert(validateTextureFile(texture_file, true));
    } else {
        assert(validateTextureFile(texture_file));
    }
#endif

    //--- Load the Texture ----//

    if (loadalphaonly) {
        num_channels = 1;
    } else {
        num_channels = 4;
    }

    // The same file loaded as an alpha-only mask and as a full image produce different data, so the
    // two must not be deduplicated against each other.
    texture_key = (loadalphaonly ? "mask:" : "image:") + texture_file;

    std::vector<unsigned char> image_data;

    if (texture_file.substr(texture_file.find_last_of('.') + 1) == "png") {
        read_png_file(texture_file.c_str(), image_data, texture_resolution.y, texture_resolution.x);
    } else { // JPEG
        read_JPEG_file(texture_file.c_str(), image_data, texture_resolution.y, texture_resolution.x);
    }

    texture_data = std::move(image_data);

    // If the texture image is too large, resize it
    if (texture_resolution.x > maximum_texture_size.x || texture_resolution.y > maximum_texture_size.y) {
        const uint2 new_texture_resolution(std::min(texture_resolution.x, maximum_texture_size.x), std::min(texture_resolution.y, maximum_texture_size.y));
        resizeTexture(new_texture_resolution);
    }
}

Visualizer::Texture::Texture(const Glyph *glyph_ptr, uint textureID, const helios::uint2 &maximum_texture_size) : textureID(textureID) {
    assert(glyph_ptr != nullptr);

    glyph = *glyph_ptr;

    // The glyph occupies only a sub-rectangle of its texture array layer, and the surrounding
    // texels of that layer are never written. A one-texel fully transparent border is added so
    // that linear filtering at the glyph boundary interpolates toward transparency rather than
    // toward whatever those unwritten texels happen to contain.
    constexpr uint border = 1;
    texture_resolution = make_uint2(glyph_ptr->size.x + 2 * border, glyph_ptr->size.y + 2 * border);

    // Texture only has 1 channel, and contains transparency data
    texture_data.assign(texture_resolution.x * texture_resolution.y, 0);
    for (int j = 0; j < glyph_ptr->size.y; j++) {
        for (int i = 0; i < glyph_ptr->size.x; i++) {
            texture_data[(i + border) + (j + border) * texture_resolution.x] = glyph_ptr->data.at(j).at(i);
        }
    }

    // If the texture image is too large, resize it
    if (texture_resolution.x > maximum_texture_size.x || texture_resolution.y > maximum_texture_size.y) {
        const uint2 new_texture_resolution(std::min(texture_resolution.x, maximum_texture_size.x), std::min(texture_resolution.y, maximum_texture_size.y));
        resizeTexture(new_texture_resolution);
    }

    num_channels = 1;

    // Keyed after the border and any clamp have been applied, so the digest describes the bytes that
    // actually get uploaded rather than the glyph they were built from.
    texture_key = "glyph:" + hashTextureContent(texture_data, texture_resolution, num_channels);
}

Visualizer::Texture::Texture(const std::vector<unsigned char> &pixel_data, uint textureID, const helios::uint2 &image_resolution, const helios::uint2 &maximum_texture_size) : textureID(textureID) {
#ifdef HELIOS_DEBUG
    assert(pixel_data.size() == 4u * image_resolution.x * image_resolution.y);
#endif

    texture_data = pixel_data;
    texture_resolution = image_resolution;
    num_channels = 4;

    // If the texture image is too large, resize it
    if (texture_resolution.x > maximum_texture_size.x || texture_resolution.y > maximum_texture_size.y) {
        const uint2 new_texture_resolution(std::min(texture_resolution.x, maximum_texture_size.x), std::min(texture_resolution.y, maximum_texture_size.y));
        resizeTexture(new_texture_resolution);
    }

    texture_key = "pixels:" + hashTextureContent(texture_data, texture_resolution, num_channels);
}

void Visualizer::Texture::resizeTexture(const helios::uint2 &new_image_resolution) {
    int old_width = texture_resolution.x;
    int old_height = texture_resolution.y;
    int new_width = new_image_resolution.x;
    int new_height = new_image_resolution.y;

    std::vector<unsigned char> new_data(new_width * new_height * num_channels);

    // map each new pixel to a floating-point src coordinate
    float x_ratio = scast<float>(old_width) / scast<float>(new_width);
    float y_ratio = scast<float>(old_height) / scast<float>(new_height);

    for (int y = 0; y < new_height; ++y) {
        float srcY = y * y_ratio;
        int y0 = std::min(scast<int>(std::floor(srcY)), old_height - 1);
        int y1 = std::min(y0 + 1, old_height - 1);
        float dy = srcY - y0;

        for (int x = 0; x < new_width; ++x) {
            float srcX = x * x_ratio;
            int x0 = std::min(scast<int>(std::floor(srcX)), old_width - 1);
            int x1 = std::min(x0 + 1, old_width - 1);
            float dx = srcX - x0;

            // for each channel, fetch 4 neighbors and lerp
            for (int c = 0; c < num_channels; ++c) {
                float p00 = texture_data[(y0 * old_width + x0) * num_channels + c];
                float p10 = texture_data[(y0 * old_width + x1) * num_channels + c];
                float p01 = texture_data[(y1 * old_width + x0) * num_channels + c];
                float p11 = texture_data[(y1 * old_width + x1) * num_channels + c];

                float top = p00 * (1.f - dx) + p10 * dx;
                float bottom = p01 * (1.f - dx) + p11 * dx;
                float value = top * (1.f - dy) + bottom * dy;

                new_data[(y * new_width + x) * num_channels + c] = scast<unsigned char>(clamp(std::round(value + 0.5f), 0.f, 255.f));
            }
        }
    }

    texture_data = std::move(new_data);
    texture_resolution = new_image_resolution;
}


bool Visualizer::findRegisteredTexture(const std::string &texture_key, const helios::uint2 &expected_resolution, uint &textureID) const {

    const auto it = texture_key_to_ID.find(texture_key);
    if (it == texture_key_to_ID.end()) {
        return false;
    }

    // The key is a digest for glyph and raw-pixel textures, so confirm the resolution before handing
    // the caller an ID. A digest collision then costs a duplicate layer instead of the wrong image.
    if (texture_manager.at(it->second).texture_resolution != expected_resolution) {
        return false;
    }

    textureID = it->second;
    return true;
}

//! Adds a texture to the manager, or returns the ID of an identical one already registered
/**
 * Every registerTexture* function funnels through here so that the deduplication and the
 * texture_key_to_ID bookkeeping cannot drift apart between them. Reusing an existing texture
 * deliberately leaves textures_dirty alone: nothing about the GPU-side texture array has changed, and
 * setting it would force the array to be re-uploaded for no reason.
 *
 * \param[in] candidate Texture to register, already constructed so that its content key and final
 *            resolution reflect any border and size clamp the constructor applied.
 * \return ID of the registered texture, which is either newly assigned or that of the existing match.
 */
uint Visualizer::registerTexture(Texture &&candidate) {

    uint existing_textureID = 0;
    if (findRegisteredTexture(candidate.texture_key, candidate.texture_resolution, existing_textureID)) {
        return existing_textureID;
    }

    const uint textureID = candidate.textureID;
    texture_key_to_ID.emplace(candidate.texture_key, textureID);
    texture_manager.try_emplace(textureID, std::move(candidate));
    textures_dirty = true;
    texture_revision++;

    return textureID;
}

uint Visualizer::registerTextureImage(const std::string &texture_file) {
#ifdef HELIOS_DEBUG
    // assert( validateTextureFile(texture_file) );
#endif

    // Keyed on the file path, so a repeat request is answered without reading the file from disk.
    const auto it = texture_key_to_ID.find("image:" + texture_file);
    if (it != texture_key_to_ID.end()) {
        return it->second;
    }

    return registerTexture(Texture(texture_file, texture_manager.size(), this->maximum_texture_size, false));
}

uint Visualizer::registerTextureImage(const std::vector<unsigned char> &texture_data, const helios::uint2 &image_resolution) {
#ifdef HELIOS_DEBUG
    assert(!texture_data.empty() && texture_data.size() == 4 * image_resolution.x * image_resolution.y);
#endif

    return registerTexture(Texture(texture_data, texture_manager.size(), image_resolution, this->maximum_texture_size));
}

uint Visualizer::registerTextureTransparencyMask(const std::string &texture_file) {
#ifdef HELIOS_DEBUG
    assert(validateTextureFile(texture_file));
#endif

    // Keyed separately from the full-image form of the same file: this one loads only the alpha
    // channel, so the two hold different data and must not be deduplicated against each other.
    const auto it = texture_key_to_ID.find("mask:" + texture_file);
    if (it != texture_key_to_ID.end()) {
        return it->second;
    }

    return registerTexture(Texture(texture_file, texture_manager.size(), this->maximum_texture_size, true));
}

uint Visualizer::registerTextureGlyph(const Glyph *glyph) {

    // Text is drawn one rectangle per character, and the colorbar rebuilds its labels on every
    // frame, so without deduplication every frame added a texture array layer per letter. The layer
    // count is what the array's immutable storage is sized to, so a growing count meant destroying,
    // reallocating and re-uploading every layer of the array on every frame.
    return registerTexture(Texture(glyph, texture_manager.size(), this->maximum_texture_size));
}

helios::uint2 Visualizer::getTextureResolution(uint textureID) const {
    if (texture_manager.find(textureID) == texture_manager.end()) {
        helios_runtime_error("ERROR (Visualizer::getTextureResolution): Texture ID " + std::to_string(textureID) + " does not exist.");
    }
    return texture_manager.at(textureID).texture_resolution;
}

bool validateTextureFile(const std::string &texture_file, bool pngonly) {
    // Locate the file relative to the working directory or the HELIOS_BUILD directory, and check that it is a regular file
    const std::filesystem::path p = helios::tryResolveFilePath(texture_file);
    if (p.empty() || !std::filesystem::is_regular_file(p)) {
        return false;
    }

    // Extract and lowercase the extension
    std::string ext = p.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](const unsigned char c) { return scast<char>(std::tolower(c)); });

    // Verify it's .png, .jpg or .jpeg
    if (pngonly) {
        if (ext != ".png") {
            return false;
        }
    } else {
        if (ext != ".png" && ext != ".jpg" && ext != ".jpeg") {
            return false;
        }
    }

    return true;
}

void *Visualizer::getWindow() const {
    return window;
}

std::vector<uint> Visualizer::getFrameBufferSize() const {
    return {Wframebuffer, Hframebuffer};
}

void Visualizer::setFrameBufferSize(int width, int height) {
    Wframebuffer = width;
    Hframebuffer = height;
}

float Visualizer::getDPIScale() const {
    // A minimized window reports zero dimensions. Nothing is rendered in that state, so the
    // identity scale is the correct answer rather than a division by zero.
    if (Wdisplay == 0 || Hdisplay == 0 || Wframebuffer == 0 || Hframebuffer == 0) {
        return 1.f;
    }
    // The scale can in principle differ between axes. Glyph rasterization takes a single size, so
    // the larger of the two is used: over-sampling one axis is harmless, under-sampling is not.
    return std::max(float(Wframebuffer) / float(Wdisplay), float(Hframebuffer) / float(Hdisplay));
}

helios::RGBcolor Visualizer::getBackgroundColor() const {
    return backgroundColor;
}

Shader Visualizer::getPrimaryShader() const {
    return primaryShader;
}

std::vector<helios::vec3> Visualizer::getCameraPosition() const {
    return {camera_lookat_center, camera_eye_location};
}

glm::mat4 Visualizer::getPerspectiveTransformationMatrix() const {
    return perspectiveTransformationMatrix;
}

glm::mat4 Visualizer::getViewMatrix() const {
    // Built from the same world up vector as updatePerspectiveTransformation(), so that the two
    // agree; cross() against a fixed +z is the zero vector for a camera looking straight down.
    const glm::vec3 world_up = cameraUpVector();

    vec3 forward = camera_lookat_center - camera_eye_location;
    forward = forward.normalize();

    vec3 right = cross(vec3(world_up.x, world_up.y, world_up.z), forward);
    right = right.normalize();

    vec3 up = cross(forward, right);
    up = up.normalize();

    glm::vec3 camera_pos{camera_eye_location.x, camera_eye_location.y, camera_eye_location.z};
    glm::vec3 lookat_pos{camera_lookat_center.x, camera_lookat_center.y, camera_lookat_center.z};
    glm::vec3 up_vec{up.x, up.y, up.z};

    return glm::lookAt(camera_pos, lookat_pos, up_vec);
}

Visualizer::LightingModel Visualizer::getPrimaryLightingModel() {
    return primaryLightingModel;
}

uint Visualizer::getDepthTexture() const {
    return depthTexture;
}
