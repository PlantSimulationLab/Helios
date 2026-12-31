/** \file "VisualizerRendering.cpp" Visualizer rendering and display functions.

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

// #include <chrono>

#include "Visualizer.h"
#include "annotation_io.h"
#include "PathTracer.h"
#include "NishitaSky.h"
#include "PathTracerCache.h"
#include "PathTracerDenoiser.h"
#include "gpu/PathTracerGPU.h"

#include <algorithm>
#include <array>

using namespace helios;

float dphi = 0.0;
float dtheta = 0.0;
float dx = 0.0;
float dy = 0.0;
float dz = 0.0;
float dx_m = 0.0;
float dy_m = 0.0;
float dscroll = 0.0;

void Visualizer::printWindow() {
    makeContextCurrent("Visualizer::printWindow");
    char outfile[100];
    if (context != nullptr) { // context has been given to visualizer via buildContextGeometry()
        Date date = context->getDate();
        Time time = context->getTime();
        std::snprintf(outfile, 100, "%02d-%02d-%4d_%02d-%02d-%02d_frame%d.jpg", date.day, date.month, date.year, time.hour, time.minute, time.second, frame_counter);
    } else {
        std::snprintf(outfile, 100, "frame%d.jpg", frame_counter);
    }
    frame_counter++;

    printWindow(outfile);
}

void Visualizer::printWindow(const char *outfile, const std::string &image_format) {
    makeContextCurrent("Visualizer::printWindow");

    // Save current navigation gizmo state and temporarily hide it for screenshot
    bool gizmo_was_visible = navigation_gizmo_enabled;
    if (gizmo_was_visible) {
        hideNavigationGizmo();
    }

    // Re-render so that the captured frame reflects the hidden navigation gizmo. This has to be a full plotUpdate():
    // a caller may hand the Visualizer a Context and capture straight away without an intervening plotUpdate(), and
    // only the full path builds that geometry.
    //
    // It is skipped only when the frame already on the GPU is the one that would be captured, which
    // requires that a render has happened, that nothing has dirtied the geometry since, and that the
    // camera has not moved. Hiding the gizmo just above deletes its geometry, so a scene that had a
    // visible gizmo always fails the dirty check and re-renders - which is exactly what the capture
    // needs.
    if (!rendered_frame_is_current || !geometry_handler.getDirtyUUIDs().empty() || geometry_handler.doesBufferNeedFullUpdate() || cameraHasChanged()) {
        this->plotUpdate(true);
    }

    std::string outfile_str = outfile;

    // Validate image format
    std::string format_lower = image_format;
    std::transform(format_lower.begin(), format_lower.end(), format_lower.begin(), ::tolower);

    bool is_png = (format_lower == "png");
    bool is_jpeg = (format_lower == "jpeg" || format_lower == "jpg");

    if (!is_png && !is_jpeg) {
        helios_runtime_error("ERROR (Visualizer::printWindow): Invalid image_format '" + image_format + "'. Must be 'jpeg', 'jpg', or 'png'.");
    }

    // Add or verify file extension
    std::string ext = getFileExtension(outfile_str);
    if (ext.empty()) {
        outfile_str += is_png ? ".png" : ".jpeg";
    } else {
        // Validate extension matches format (getFileExtension returns extension with leading dot, e.g., ".jpg")
        std::string ext_lower = ext;
        std::transform(ext_lower.begin(), ext_lower.end(), ext_lower.begin(), ::tolower);
        if (is_png && ext_lower != ".png") {
            helios_runtime_error("ERROR (Visualizer::printWindow): File extension '" + ext + "' does not match image_format 'png'.");
        } else if (is_jpeg && ext_lower != ".jpg" && ext_lower != ".jpeg") {
            helios_runtime_error("ERROR (Visualizer::printWindow): File extension '" + ext + "' does not match image_format 'jpeg'.");
        }
    }

    // Warn if transparent background requested with JPEG format
    if (background_is_transparent && is_jpeg && message_flag) {
        std::cerr << "WARNING (Visualizer::printWindow): Transparent background requested but JPEG format does not support transparency. Output will have opaque background." << std::endl;
    }

    // Ensure window is visible and rendering is complete
    if (window != nullptr && !headless) {
        // Check if window is minimized or occluded
        int window_attrib = glfwGetWindowAttrib((GLFWwindow *) window, GLFW_ICONIFIED);
        if (window_attrib == GLFW_TRUE) {
            std::cerr << "WARNING (printWindow): Window is minimized - screenshot may be unreliable" << std::endl;
        }

        glfwPollEvents();
    }

    // Temporarily delete the transparent background checkerboard rectangle for screenshot
    // (we want the actual scene with transparent background, not the checkerboard)
    bool had_transparent_background = background_is_transparent && background_rectangle_ID != 0;
    if (had_transparent_background) {
        // Delete the checkerboard completely
        geometry_handler.deleteGeometry(background_rectangle_ID);
        background_rectangle_ID = 0;

        renderOnTransparentBackground();
    }

    // Additional safety: ensure all OpenGL commands have completed
    glFinish();

    // Handle screenshot based on format and headless mode
    if (is_png) {
        // PNG output
        if (headless && offscreenFramebufferID != 0) {
            // In headless mode, read pixels from the offscreen framebuffer
            std::vector<helios::RGBAcolor> pixels = readOffscreenPixelsRGBA(background_is_transparent);
            if (pixels.empty()) {
                helios_runtime_error("ERROR (Visualizer::printWindow): Failed to read pixels from offscreen framebuffer.");
            }

            int result = write_PNG_file(outfile_str.c_str(), Wframebuffer, Hframebuffer, pixels, message_flag);
            if (result == 0) {
                helios_runtime_error("ERROR (Visualizer::printWindow): Failed to save screenshot to " + outfile_str);
            }
        } else {
            // In windowed mode, use the traditional framebuffer reading
            int result = write_PNG_file(outfile_str.c_str(), Wframebuffer, Hframebuffer, buffers_swapped_since_render, background_is_transparent, message_flag);
            if (result == 0) {
                helios_runtime_error("ERROR (Visualizer::printWindow): Failed to save screenshot to " + outfile_str);
            }
        }
    } else {
        // JPEG output
        if (headless && offscreenFramebufferID != 0) {
            // In headless mode, read pixels from the offscreen framebuffer
            std::vector<helios::RGBcolor> pixels = readOffscreenPixels();
            if (pixels.empty()) {
                helios_runtime_error("ERROR (Visualizer::printWindow): Failed to read pixels from offscreen framebuffer.");
            }

            int result = write_JPEG_file(outfile_str.c_str(), Wframebuffer, Hframebuffer, pixels, message_flag);
            if (result == 0) {
                helios_runtime_error("ERROR (Visualizer::printWindow): Failed to save screenshot to " + outfile_str);
            }
        } else {
            // In windowed mode, use the traditional framebuffer reading
            int result = write_JPEG_file(outfile_str.c_str(), Wframebuffer, Hframebuffer, buffers_swapped_since_render, message_flag);
            if (result == 0) {
                helios_runtime_error("ERROR (Visualizer::printWindow): Failed to save screenshot to " + outfile_str);
            }
        }
    }

    // Restore the transparent background checkerboard rectangle if it was active
    if (had_transparent_background) {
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

        std::string texture_path = helios::resolvePluginAsset("visualizer", "textures/transparent.jpg").string();
        background_rectangle_ID = addRectangleByVertices(vertices, texture_path.c_str(), uvs, COORDINATES_WINDOW_NORMALIZED);
    }

    // Restore the navigation gizmo. Only the setting is restored: its geometry is rebuilt by the next render (see prepareFrameGeometry()).
    // Rebuilding it here put geometry back that the frame just captured does not contain, so the frame was out of date the moment
    // it was captured: reading its pixels back afterwards was refused, and the next capture rendered again for nothing.
    if (gizmo_was_visible) {
        navigation_gizmo_enabled = true;
    }
}

void Visualizer::renderOnTransparentBackground() {
    // Update buffers to reflect any geometry deleted or hidden
    transferBufferData();

    // Ensure GPU has finished processing before rendering
    glFinish();

    // Bind the appropriate framebuffer
    if (headless && offscreenFramebufferID != 0) {
        // Render into the multisampled framebuffer when one exists; it is blit-resolved into the
        // single-sampled color texture before any readback.
        glBindFramebuffer(GL_FRAMEBUFFER, offscreenMultisampleFramebufferID != 0 ? offscreenMultisampleFramebufferID : offscreenFramebufferID);
        glViewport(0, 0, Wframebuffer, Hframebuffer);
    } else {
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glViewport(0, 0, Wframebuffer, Hframebuffer);
        // In windowed mode, explicitly set draw buffer to back buffer
        glDrawBuffer(GL_BACK);
    }

    // Clear with transparent background
    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    // Set up shader and render
    primaryShader.useShader();
    updatePerspectiveTransformation();
    primaryShader.setTransformationMatrix(perspectiveTransformationMatrix);
    primaryShader.setViewMatrix(cameraViewMatrix);
    primaryShader.setProjectionMatrix(cameraProjectionMatrix);
    primaryShader.enableTextureMaps();
    primaryShader.enableTextureMasks();
    uploadFrameUniforms(primaryShader);

    renderDepthPrepass();
    render(false);

    // After re-rendering, the content is in the BACK buffer (not swapped yet)
    // Force read buffer to BACK for the screenshot
    if (!headless) {
        glReadBuffer(GL_BACK);
    }
    buffers_swapped_since_render = false;
}

helios::vec4 Visualizer::buildImageDisplayGeometry(const std::vector<unsigned char> &pixel_data, uint width_pixels, uint height_pixels) {
    if (pixel_data.empty()) {
        helios_runtime_error("ERROR (Visualizer::displayImage): Pixel data was empty.");
    }
    if (pixel_data.size() != 4 * width_pixels * height_pixels) {
        helios_runtime_error("ERROR (Visualizer::displayImage): Pixel data size does not match the given width and height. Argument 'pixel_data' must have length of 4*width_pixels*height_pixels.");
    }

    // Clear out any existing geometry
    geometry_handler.clearAllGeometry();

    resetCachedGeometryIDs();

    // Register the data as a texture
    uint textureID = registerTextureImage(pixel_data, helios::make_uint2(width_pixels, height_pixels));

    // Figure out size to render
    vec2 image_size;
    float data_aspect = float(width_pixels) / float(height_pixels);
    float window_aspect = float(Wdisplay) / float(Hdisplay);
    if (data_aspect > window_aspect) {
        // fill width, shrink height
        image_size = make_vec2(1.0f, window_aspect / data_aspect);
    } else {
        // fill height, shrink width
        image_size = make_vec2(data_aspect / window_aspect, 1.0f);
    }

    constexpr vec3 center(0.5, 0.5, 0);
    const std::vector vertices{center + make_vec3(-0.5f * image_size.x, -0.5f * image_size.y, 0.f), center + make_vec3(+0.5f * image_size.x, -0.5f * image_size.y, 0.f), center + make_vec3(+0.5f * image_size.x, +0.5f * image_size.y, 0.f),
                               center + make_vec3(-0.5f * image_size.x, +0.5f * image_size.y, 0.f)};
    const std::vector<vec2> uvs{{0, 0}, {1, 0}, {1, 1}, {0, 1}};

    size_t UUID = geometry_handler.sampleUUID();
    geometry_handler.addGeometry(UUID, GeometryHandler::GEOMETRY_TYPE_RECTANGLE, vertices, RGBA::black, uvs, textureID, false, false, COORDINATES_WINDOW_NORMALIZED, true, false);

    hideWatermark();

    // Save navigation gizmo state before hiding it (so we can restore it when building geometry)
    navigation_gizmo_was_enabled_before_image_display = navigation_gizmo_enabled;
    hideNavigationGizmo();

    return make_vec4(center.x - 0.5f * image_size.x, center.y - 0.5f * image_size.y, center.x + 0.5f * image_size.x, center.y + 0.5f * image_size.y);
}

void Visualizer::displayImage(const std::vector<unsigned char> &pixel_data, uint width_pixels, uint height_pixels) {
    buildImageDisplayGeometry(pixel_data, width_pixels, height_pixels);

    plotInteractive();
}


void Visualizer::displayImage(const std::string &file_name) {
    if (!validateTextureFile(file_name)) {
        helios_runtime_error("ERROR (Visualizer::displayImage): File " + file_name + " does not exist or is not a valid image file.");
    }

    std::vector<unsigned char> image_data;
    uint image_width, image_height;

    if (file_name.substr(file_name.find_last_of('.') + 1) == "png") {
        read_png_file(file_name.c_str(), image_data, image_height, image_width);
    } else { // JPEG
        read_JPEG_file(file_name.c_str(), image_data, image_height, image_width);
    }

    displayImage(image_data, image_width, image_height);
}

void Visualizer::displayImageWithBoundingBoxes(const std::string &image_file, const std::string &bbox_file, const std::string &classes_file, float line_width, uint fontsize) {

    if (!validateTextureFile(image_file)) {
        helios_runtime_error("ERROR (Visualizer::displayImageWithBoundingBoxes): File " + image_file + " does not exist or is not a valid image file.");
    }

    // Validated here rather than being left to addLine(), which would report the DPI-scaled width and not the value the caller passed.
    if (line_width <= 0.f) {
        helios_runtime_error("ERROR (Visualizer::displayImageWithBoundingBoxes): Line width must be positive (got " + std::to_string(line_width) + ").");
    }
    if (line_width * getDPIScale() > 100.f) {
        helios_runtime_error("ERROR (Visualizer::displayImageWithBoundingBoxes): Line width " + std::to_string(line_width) + " scales to " + std::to_string(line_width * getDPIScale()) +
                             " framebuffer pixels on this display, which exceeds the maximum supported width of 100. Please specify a smaller line width value.");
    }

    const std::vector<BoundingBox> bounding_boxes = readBoundingBoxFile(bbox_file);

    // An explicitly given class name file must exist. When none is given, "classes.txt" beside the annotation file is used if it is there, and otherwise boxes are labeled with their numeric class ID.
    std::map<uint, std::string> class_names;
    if (!classes_file.empty()) {
        class_names = readBoundingBoxClassNames(classes_file);
    } else {
        const std::filesystem::path sibling_classes_file = helios::resolveFilePath(bbox_file).parent_path() / "classes.txt";
        if (std::filesystem::exists(sibling_classes_file)) {
            class_names = readBoundingBoxClassNames(sibling_classes_file.string());
        }
    }

    if (message_flag && bounding_boxes.empty()) {
        std::cout << "Note (Visualizer::displayImageWithBoundingBoxes): The bounding box annotation file '" << bbox_file << "' contains no boxes, so the image is displayed without an overlay." << std::endl;
    }

    std::vector<unsigned char> image_data;
    uint image_width, image_height;

    if (image_file.substr(image_file.find_last_of('.') + 1) == "png") {
        read_png_file(image_file.c_str(), image_data, image_height, image_width);
    } else { // JPEG
        read_JPEG_file(image_file.c_str(), image_data, image_height, image_width);
    }

    const vec4 image_extent = buildImageDisplayGeometry(image_data, image_width, image_height);

    addBoundingBoxOverlay(bounding_boxes, class_names, image_extent, line_width, fontsize);

    plotInteractive();
}

void Visualizer::displayImageWithSegmentationMasks(const std::string &image_file, const std::string &mask_file, float fill_opacity, float line_width, uint fontsize, bool show_labels) {

    if (!validateTextureFile(image_file)) {
        helios_runtime_error("ERROR (Visualizer::displayImageWithSegmentationMasks): File " + image_file + " does not exist or is not a valid image file.");
    }

    if (fill_opacity < 0.f || fill_opacity > 1.f) {
        helios_runtime_error("ERROR (Visualizer::displayImageWithSegmentationMasks): Fill opacity must be between 0 and 1 (got " + std::to_string(fill_opacity) + ").");
    }

    // Validated here rather than being left to addLine(), which would report the DPI-scaled width and not the value the caller passed.
    if (line_width <= 0.f) {
        helios_runtime_error("ERROR (Visualizer::displayImageWithSegmentationMasks): Line width must be positive (got " + std::to_string(line_width) + ").");
    }
    if (line_width * getDPIScale() > 100.f) {
        helios_runtime_error("ERROR (Visualizer::displayImageWithSegmentationMasks): Line width " + std::to_string(line_width) + " scales to " + std::to_string(line_width * getDPIScale()) +
                             " framebuffer pixels on this display, which exceeds the maximum supported width of 100. Please specify a smaller line width value.");
    }

    // The image is named so that a mask file describing several images still resolves to the one being displayed.
    const std::vector<SegmentationMask> masks = readSegmentationMaskFile(mask_file, image_file);

    if (message_flag && masks.empty()) {
        std::cout << "Note (Visualizer::displayImageWithSegmentationMasks): The segmentation mask file '" << mask_file << "' contains no masks for this image, so the image is displayed without an overlay."
                  << std::endl;
    }

    std::vector<unsigned char> image_data;
    uint image_width, image_height;

    if (image_file.substr(image_file.find_last_of('.') + 1) == "png") {
        read_png_file(image_file.c_str(), image_data, image_height, image_width);
    } else { // JPEG
        read_JPEG_file(image_file.c_str(), image_data, image_height, image_width);
    }

    const vec4 image_extent = buildImageDisplayGeometry(image_data, image_width, image_height);

    addSegmentationMaskOverlay(masks, image_extent, fill_opacity, line_width, fontsize, show_labels);

    plotInteractive();
}

void Visualizer::getWindowPixelsRGB(uint *buffer) const {
    makeContextCurrent("Visualizer::getWindowPixelsRGB");
    // This reads back whatever frame is on the GPU and renders nothing itself. Before any render that is an empty buffer, and
    // after a change to what is drawn it is the frame from before the change; either was returned silently as if it were the
    // current image.
    if (!rendered_frame_is_current || !geometry_handler.getDirtyUUIDs().empty() || geometry_handler.doesBufferNeedFullUpdate()) {
        helios_runtime_error("ERROR (Visualizer::getWindowPixelsRGB): No frame has been rendered since the scene or the view was last changed, so the frame buffer does not hold the current image. "
                             "Call plotUpdate() (or plotOnce()) before reading back the pixels, or use printWindow(), which renders the frame itself when needed.");
    }
    std::vector<GLubyte> buff;
    buff.resize(3 * Wframebuffer * Hframebuffer);

    // Set proper pixel alignment
    glPixelStorei(GL_PACK_ALIGNMENT, 1);

    // Handle different pixel reading approaches based on headless mode
    if (headless && offscreenFramebufferID != 0) {
        // In headless mode with offscreen framebuffer, ensure we're reading from the correct framebuffer
        // Bind the offscreen framebuffer to ensure we read from the rendered content
        GLint current_framebuffer;
        glGetIntegerv(GL_FRAMEBUFFER_BINDING, &current_framebuffer);

        // Rendering targets a multisampled framebuffer when anti-aliasing is active; resolve it into
        // the single-sampled color texture before reading, or this reads an unrendered attachment.
        resolveOffscreenMultisampleFramebuffer();

        glBindFramebuffer(GL_FRAMEBUFFER, offscreenFramebufferID);

        // Completeness is checked on the framebuffer being read, after binding it. Whatever was bound on entry is irrelevant
        // here, and is commonly framebuffer 0 (printWindow() leaves it bound). An EGL context is surfaceless, so it has no
        // default framebuffer and framebuffer 0 reports GL_FRAMEBUFFER_UNDEFINED.
        const GLenum framebuffer_status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
        if (framebuffer_status != GL_FRAMEBUFFER_COMPLETE) {
            glBindFramebuffer(GL_FRAMEBUFFER, current_framebuffer);
            helios_runtime_error("ERROR (getWindowPixelsRGB): The offscreen framebuffer is not complete (status: " + std::to_string(framebuffer_status) + ")");
        }

        // Framebuffer objects don't use front/back buffer concepts, read directly
        glReadPixels(0, 0, GLsizei(Wframebuffer), GLsizei(Hframebuffer), GL_RGB, GL_UNSIGNED_BYTE, &buff[0]);
        GLenum error = glGetError();

        // Restore the previous framebuffer binding
        glBindFramebuffer(GL_FRAMEBUFFER, current_framebuffer);

        if (error != GL_NO_ERROR) {
            helios_runtime_error("ERROR (getWindowPixelsRGB): glReadPixels failed in headless mode (error: " + std::to_string(error) + ")");
        }
    } else {
        const GLenum framebuffer_status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
        if (framebuffer_status != GL_FRAMEBUFFER_COMPLETE) {
            helios_runtime_error("ERROR (getWindowPixelsRGB): Framebuffer is not complete (status: " + std::to_string(framebuffer_status) + ")");
        }

        // In windowed mode, robustly determine which buffer contains rendered content
        // Sample multiple pixels to avoid false negatives from legitimately black pixels
        const int num_samples = 9;
        const uint sample_positions[][2] = {{Wframebuffer / 4, Hframebuffer / 4},     {Wframebuffer / 2, Hframebuffer / 4},     {3 * Wframebuffer / 4, Hframebuffer / 4},
                                            {Wframebuffer / 4, Hframebuffer / 2},     {Wframebuffer / 2, Hframebuffer / 2},     {3 * Wframebuffer / 4, Hframebuffer / 2},
                                            {Wframebuffer / 4, 3 * Hframebuffer / 4}, {Wframebuffer / 2, 3 * Hframebuffer / 4}, {3 * Wframebuffer / 4, 3 * Hframebuffer / 4}};
        GLubyte test_pixels[num_samples * 3];

        auto count_non_black_pixels = [](const GLubyte *pixels, int count) -> int {
            int non_black = 0;
            for (int i = 0; i < count * 3; i += 3) {
                if (pixels[i] > 5 || pixels[i + 1] > 5 || pixels[i + 2] > 5) { // Use small threshold to account for compression artifacts
                    non_black++;
                }
            }
            return non_black;
        };

        int back_buffer_content_score = 0;
        int front_buffer_content_score = 0;

        // Test back buffer with multiple samples
        glReadBuffer(GL_BACK);
        GLenum error = glGetError();
        if (error == GL_NO_ERROR) {
            glFinish();
            for (int i = 0; i < num_samples; i++) {
                glReadPixels(sample_positions[i][0], sample_positions[i][1], 1, 1, GL_RGB, GL_UNSIGNED_BYTE, &test_pixels[i * 3]);
            }
            if (glGetError() == GL_NO_ERROR) {
                back_buffer_content_score = count_non_black_pixels(test_pixels, num_samples);
            }
        }

        // Test front buffer with multiple samples
        glReadBuffer(GL_FRONT);
        error = glGetError();
        if (error == GL_NO_ERROR) {
            glFinish();
            for (int i = 0; i < num_samples; i++) {
                glReadPixels(sample_positions[i][0], sample_positions[i][1], 1, 1, GL_RGB, GL_UNSIGNED_BYTE, &test_pixels[i * 3]);
            }
            if (glGetError() == GL_NO_ERROR) {
                front_buffer_content_score = count_non_black_pixels(test_pixels, num_samples);
            }
        }

        // Choose the buffer with higher content score, prefer back buffer if scores are equal
        if (back_buffer_content_score >= front_buffer_content_score && back_buffer_content_score > 0) {
            glReadBuffer(GL_BACK);
        } else if (front_buffer_content_score > 0) {
            glReadBuffer(GL_FRONT);
        } else {
            // Neither buffer has detectable content, default to back buffer
            glReadBuffer(GL_BACK);
            error = glGetError();
            if (error != GL_NO_ERROR) {
                glReadBuffer(GL_FRONT);
                error = glGetError();
                if (error != GL_NO_ERROR) {
                    helios_runtime_error("ERROR (getWindowPixelsRGB): Cannot set read buffer");
                }
            }
        }

        glReadPixels(0, 0, GLsizei(Wframebuffer), GLsizei(Hframebuffer), GL_RGB, GL_UNSIGNED_BYTE, &buff[0]);
        error = glGetError();
        if (error != GL_NO_ERROR) {
            helios_runtime_error("ERROR (getWindowPixelsRGB): glReadPixels failed");
        }
    }

    glFinish();

    // glReadPixels returns the rows bottom-up. They are returned top-down, row 0 at the top of the image, the orientation of an image saved by printWindow(),
    // of getPixelUUIDs() and getDepthImage(), and of radiation camera images, so that the same (row, column) is the same pixel in all of them.
    const size_t row_length = size_t(3) * size_t(Wframebuffer);
    for (size_t row = 0; row < size_t(Hframebuffer); row++) {
        const size_t source_row = size_t(Hframebuffer) - 1 - row;
        for (size_t i = 0; i < row_length; i++) {
            buffer[row * row_length + i] = (unsigned int) buff[source_row * row_length + i];
        }
    }
}

void Visualizer::getWindowPixelsRGB(std::vector<uint> &pixel_data, uint &width_pixels, uint &height_pixels) const {
    makeContextCurrent("Visualizer::getWindowPixelsRGB");
    width_pixels = Wframebuffer;
    height_pixels = Hframebuffer;

    // Sizing the buffer here rather than trusting the caller removes the opportunity to undersize
    // it: the framebuffer is larger than the requested window on a high-DPI display, so a buffer
    // sized from the window dimensions is too small by the square of the DPI scale factor.
    pixel_data.resize(size_t(3) * size_t(Wframebuffer) * size_t(Hframebuffer));

    getWindowPixelsRGB(pixel_data.data());
}

void Visualizer::getDepthMap(float *buffer) {
    makeContextCurrent("Visualizer::getDepthMap");

    // The caller sizes this buffer from the window dimensions, but the depth image has the dimensions of the framebuffer. Where the two differ the image does not fit, and copying the part that does would
    // hand back rows of the wrong length.
    if (Wframebuffer != Wdisplay || Hframebuffer != Hdisplay) {
        helios_runtime_error("ERROR (Visualizer::getDepthMap): The framebuffer (" + std::to_string(Wframebuffer) + "x" + std::to_string(Hframebuffer) + " pixels) is larger than the window (" + std::to_string(Wdisplay) + "x" +
                             std::to_string(Hdisplay) + "), as it is on a high-DPI display, so the depth map does not fit in a buffer sized from the window. Use the overload of getDepthMap() that takes a std::vector, which sizes the buffer itself.");
    }

    std::vector<float> depth_pixels;
    uint width, height;
    getDepthMap(depth_pixels, width, height);
    for (size_t i = 0; i < depth_pixels.size(); ++i) {
        buffer[i] = depth_pixels[i];
    }
}

void Visualizer::getDepthMap(std::vector<float> &depth_pixels, uint &width_pixels, uint &height_pixels) {

    updateDepthBuffer();

    // The depth buffer is rendered at the framebuffer resolution, which is larger than the window on a high-DPI display
    width_pixels = Wframebuffer;
    height_pixels = Hframebuffer;

    depth_pixels.resize(depth_buffer_data.size());

    // normalize data and invert the color space so white=closest, black = furthest
    float depth_min = (std::numeric_limits<float>::max)();
    float depth_max = (std::numeric_limits<float>::min)();
    for (auto depth: depth_buffer_data) {
        if (depth < depth_min) {
            depth_min = depth;
        }
        if (depth > depth_max) {
            depth_max = depth;
        }
    }
    // The depth buffer holds the rows bottom-up, as OpenGL reads them. They are returned top-down, row 0 at the top of the image, the orientation of
    // getWindowPixelsRGB(), getPixelUUIDs(), getDepthImage() and an image saved by printWindow(), so that the same (row, column) is the same pixel in all of them.
    for (size_t row = 0; row < size_t(Hframebuffer); row++) {
        const size_t source_row = size_t(Hframebuffer) - 1 - row;
        for (size_t column = 0; column < size_t(Wframebuffer); column++) {
            float value = std::round((depth_buffer_data.at(source_row * Wframebuffer + column) - depth_min) / (depth_max - depth_min) * 255);
            value = clamp(value, 0.f, 255.f);
            depth_pixels.at(row * Wframebuffer + column) = 255.f - value;
        }
    }
}

void Visualizer::getWindowSize(uint &width, uint &height) const {
    width = Wdisplay;
    height = Hdisplay;
}

void Visualizer::getFramebufferSize(uint &width, uint &height) const {
    width = Wframebuffer;
    height = Hframebuffer;
}

void Visualizer::closeWindow() const {
    // An EGL headless Visualizer owns no window and never initialized GLFW, so there is nothing to
    // hide and calling into GLFW here would be an error.
    if (window == nullptr) {
        return;
    }
    glfwHideWindow((GLFWwindow *) window);
    glfwPollEvents();
}

std::vector<helios::vec3> Visualizer::plotInteractive() {
    makeContextCurrent("Visualizer::plotInteractive");
    // Interactive plotting needs a window to show and a keyboard to read; a headless Visualizer has
    // neither. Saying so is better than the alternatives, which are a 1x1 window that never appears
    // (GLFW headless) or a null window handle passed straight into GLFW (EGL headless).
    if (headless) {
        helios_runtime_error("ERROR (Visualizer::plotInteractive): The Visualizer was constructed in headless mode, which has no window to interact with. Use plotUpdate() and printWindow() to render to a file instead.");
    }
    if (message_flag) {
        std::cout << "Generating interactive plot..." << std::flush;
    }


    // Update the Context geometry
    buildContextGeometry_private();

    // Set the view to fit window
    // Only a camera nobody has set is fitted to the scene. Judging that by the default coordinates
    // alone moved a camera that had been set to them on purpose.
    if (!camera_position_set_by_user && camera_lookat_center.x == 0 && camera_lookat_center.y == 0 && camera_lookat_center.z == 0) { // default center
        if (camera_eye_location.x < 1e-4 && camera_eye_location.y < 1e-4 && camera_eye_location.z == 2.f) { // default eye position

            vec3 center_sph;
            vec3 radius;
            geometry_handler.getDomainBoundingSphere(center_sph, radius);
            float domain_bounding_radius = radius.magnitude();

            vec2 xbounds, ybounds, zbounds;
            geometry_handler.getDomainBoundingBox(xbounds, ybounds, zbounds);
            camera_lookat_center = make_vec3(0.5f * (xbounds.x + xbounds.y), 0.5f * (ybounds.x + ybounds.y), zbounds.x);
            camera_eye_location = camera_lookat_center + sphere2cart(make_SphericalCoord(2.f * domain_bounding_radius, 20.f * PI_F / 180.f, 0));
        }
    }

    // Colorbar - update with aspect ratio correction
    updateColorbar();

    // Watermark
    updateWatermark();

    // Navigation gizmo - initialize before entering render loop
    if (navigation_gizmo_enabled) {
        updateNavigationGizmo();
        previous_camera_eye_location = camera_eye_location;
        previous_camera_lookat_center = camera_lookat_center;
    }

    transferBufferData();

    assert(checkerrors());

    bool shadow_flag = (primaryLightingModel == Visualizer::LIGHTING_PHONG_SHADOWED);

    if (shadow_flag) {
        createShadowFramebuffer();
    }

    assert(checkerrors());

    std::vector<vec3> camera_output;

    glfwShowWindow((GLFWwindow *) window);

    do {
        // Update navigation gizmo if camera has changed
        if (navigation_gizmo_enabled && cameraHasChanged()) {
            updateNavigationGizmo();
            previous_camera_eye_location = camera_eye_location;
            previous_camera_lookat_center = camera_lookat_center;
            // Transfer updated geometry to GPU immediately after updating gizmo
            transferBufferData();
        }

        if (shadow_flag) {
            assert(checkerrors());
            renderShadowCascades();
            renderLightSourceShadowMaps();
        }

        // Render to the screen
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glViewport(0, 0, Wframebuffer, Hframebuffer);

        if (background_is_transparent) {
            glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
        } else {
            glClearColor(backgroundColor.r, backgroundColor.g, backgroundColor.b, 1.0f);
        }

        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        primaryShader.useShader();

        updatePerspectiveTransformation();

        primaryShader.setTransformationMatrix(perspectiveTransformationMatrix);
        primaryShader.setViewMatrix(cameraViewMatrix);
        primaryShader.setProjectionMatrix(cameraProjectionMatrix);

        primaryShader.enableTextureMaps();
        primaryShader.enableTextureMasks();

        uploadFrameUniforms(primaryShader);

        bindShadowMap();

        buffers_swapped_since_render = false;
        renderDepthPrepass();
        render(false);

        assert(checkerrors());

        glfwPollEvents();
        getViewKeystrokes(camera_eye_location, camera_lookat_center);

        glfwSwapBuffers((GLFWwindow *) window);
        buffers_swapped_since_render = true;

        glfwWaitEventsTimeout(1.0 / 30.0);

        int width, height;
        glfwGetFramebufferSize((GLFWwindow *) window, &width, &height);
        Wframebuffer = width;
        Hframebuffer = height;
    } while (glfwGetKey((GLFWwindow *) window, GLFW_KEY_ESCAPE) != GLFW_PRESS && glfwWindowShouldClose((GLFWwindow *) window) == 0);

    // Closing the window latches GLFW's should-close flag, and nothing else ever clears it. Leaving
    // it set would make every later plotInteractive() on this Visualizer fall straight back out of
    // the loop above, so a program that displays several images in sequence would block on the
    // first and then flash the rest past in a single frame each. Closing with the escape key did
    // not have that effect, because that condition is transient -- which made the behavior depend
    // on how the user dismissed the window.
    if (window != nullptr) {
        glfwSetWindowShouldClose((GLFWwindow *) window, GLFW_FALSE);
    }

    glfwPollEvents();

    assert(checkerrors());

    camera_output.push_back(camera_eye_location);
    camera_output.push_back(camera_lookat_center);

    if (message_flag) {
        std::cout << "done." << std::endl;
    }

    return camera_output;
}

void Visualizer::plotOnce(bool getKeystrokes) {
    makeContextCurrent("Visualizer::plotOnce");

    // plotOnce() is the body of plotInteractive()'s render loop, exposed so an external loop (e.g.
    // ProjectBuilder's ImGui frame) can drive rendering itself. plotInteractive() uploads geometry
    // once before entering its loop; an external caller has no such preamble, so the upload has to
    // happen here. Without it, render() draws using the CPU-side primitive counts against GPU
    // buffers that were only glGenBuffers'd and never filled - and a freshly constructed Visualizer
    // always has at least the gradient background rectangle queued by initialize(), so
    // glMultiDrawArrays() fetches from a zero-byte vertex buffer and the driver faults.
    //
    // Unlike plotUpdate(), this deliberately does NOT call buildContextGeometry_private():
    // plotOnce() is the cheap re-render path and must not re-walk the Context. transferBufferData()
    // returns immediately when no geometry is dirty, so the steady-state cost is a single branch.
    transferBufferData();

    bool shadow_flag = (primaryLightingModel == Visualizer::LIGHTING_PHONG_SHADOWED);

    if (shadow_flag) {
        createShadowFramebuffer();
    }

    if (shadow_flag) {
        renderShadowCascades();
        renderLightSourceShadowMaps();
    }

    assert(checkerrors());

    // Render to the screen or offscreen framebuffer depending on headless mode
    if (headless && offscreenFramebufferID != 0) {
        // Render into the multisampled framebuffer when one exists; it is blit-resolved into the
        // single-sampled color texture before any readback. Falls back to rendering directly into
        // the single-sampled framebuffer when anti-aliasing is off or the driver refused it.
        glBindFramebuffer(GL_FRAMEBUFFER, offscreenMultisampleFramebufferID != 0 ? offscreenMultisampleFramebufferID : offscreenFramebufferID);
        glViewport(0, 0, Wframebuffer, Hframebuffer);
    } else {
        // Render to the default framebuffer for windowed mode
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glViewport(0, 0, Wframebuffer, Hframebuffer);
    }

    if (background_is_transparent) {
        glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
    } else {
        glClearColor(backgroundColor.r, backgroundColor.g, backgroundColor.b, 1.0f);
    }

    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    primaryShader.useShader();

    updatePerspectiveTransformation();

    primaryShader.setTransformationMatrix(perspectiveTransformationMatrix);
    primaryShader.setViewMatrix(cameraViewMatrix);
    primaryShader.setProjectionMatrix(cameraProjectionMatrix);

    primaryShader.enableTextureMaps();
    primaryShader.enableTextureMasks();

    uploadFrameUniforms(primaryShader);

    bindShadowMap();

    // Set buffer state before rendering (plotOnce doesn't call glfwSwapBuffers)
    buffers_swapped_since_render = false;
    renderDepthPrepass();
    render(false);
    // The frame on the GPU now reflects the Visualizer's geometry and camera. Anything changed below (the camera moved from the
    // keyboard) makes it out of date again.
    rendered_frame_is_current = true;

    // glfwPollEvents();
    if (getKeystrokes) {
        getViewKeystrokes(camera_eye_location, camera_lookat_center);

        // Update navigation gizmo if camera has changed
        if (navigation_gizmo_enabled && cameraHasChanged()) {
            updateNavigationGizmo();
            previous_camera_eye_location = camera_eye_location;
            previous_camera_lookat_center = camera_lookat_center;
            // Transfer updated geometry to GPU
            transferBufferData();
        }
    }

    // Only track the window's framebuffer size in windowed mode. The headless context is backed by
    // a 1x1 dummy window (see createOffscreenContext()), so querying it here would shrink
    // Wframebuffer/Hframebuffer to 1x1 and corrupt every subsequent getWindowPixelsRGB(),
    // printWindow() and depth-buffer call, all of which size themselves off these members.
    if (!headless && window != nullptr) {
        int width, height;
        glfwGetFramebufferSize((GLFWwindow *) window, &width, &height);
        Wframebuffer = width;
        Hframebuffer = height;
    }
}

void Visualizer::transferBufferData() {
    assert(checkerrors());

    if (phong_material_table_upload_pending) {
        uploadPhongMaterialTable(phong_material_table_data);
        uploadNormalMapMaterialTable(normal_map_material_table_data);
        phong_material_table_upload_pending = false;
    }
    partial_uploads_last_transfer = 0;

    const auto &dirty = geometry_handler.getDirtyUUIDs();
    if (dirty.empty() && !geometry_handler.doesBufferNeedFullUpdate()) {
        // No geometry changed, so the buffer rewrites below would all restore identical contents -
        // skip them. The texture array is tracked by a separate flag and texArray==0 means the array
        // object does not exist at all, so that check must not be skipped along with them. It is
        // repeated verbatim after the geometry upload below.
        if (textures_dirty || texArray == 0) {
            transferTextureData();
            textures_dirty = false;
        }
        if (normal_map_layers != normal_map_layers_uploaded || normal_map_array == 0) {
            transferNormalMapData();
        }
        return;
    }

    // Geometry changed, so the extent of the shadow casters may have too
    shadow_caster_bounds_dirty = true;

    // The colour frame on the GPU was drawn from the geometry before this upload. The annotation pass uploads geometry without
    // rendering that frame, and printWindow() must not then capture it as current.
    rendered_frame_is_current = false;

    // Whether a buffer needs reallocating is decided against the size recorded when it was last
    // uploaded, rather than by asking the driver with glGetBufferParameteriv. That query is a
    // synchronous round trip, and there are twelve buffers for each of four geometry types, so
    // asking cost 48 pipeline stalls on every call.
    //
    // When the size is unchanged there is deliberately no full-buffer glBufferSubData here: the
    // per-dirty-primitive loop further down writes exactly the primitives that changed, so
    // rewriting the whole buffer first uploaded the entire scene twice on every frame that touched
    // any geometry at all. The case the incremental loop cannot cover is a buffer whose contents
    // were rearranged without every affected primitive being marked dirty, which is what
    // doesBufferNeedFullUpdate() reports.
    const bool force_full_upload = geometry_handler.doesBufferNeedFullUpdate();

    // Whether each buffer was sent whole by this call, [geometry type][buffer]: its changed
    // primitives then need no second, partial upload below.
    std::array<std::array<bool, 12>, GeometryHandler::all_geometry_types.size()> uploaded_whole{};

    auto ensureArrayBuffer = [&](GLuint buf, GLenum target, GLsizeiptr size, const void *data, GLsizeiptr &last_uploaded_size) -> bool {
        if (size == last_uploaded_size && !force_full_upload) {
            return false;
        }
        glBindBuffer(target, buf);
        if (size != last_uploaded_size) {
            glBufferData(target, size, data, GL_STATIC_DRAW);
        } else {
            glBufferSubData(target, 0, size, data);
        }
        last_uploaded_size = size;
        return true;
    };

    auto ensureTextureBuffer = [&](GLuint buf, GLuint tex, GLenum format, GLsizeiptr size, const void *data, GLsizeiptr &last_uploaded_size) -> bool {
        if (size == last_uploaded_size && !force_full_upload) {
            glBindTexture(GL_TEXTURE_BUFFER, tex);
            glTexBuffer(GL_TEXTURE_BUFFER, format, buf);
            return false;
        }
        glBindBuffer(GL_TEXTURE_BUFFER, buf);
        if (size != last_uploaded_size) {
            glBufferData(GL_TEXTURE_BUFFER, size, data, GL_STATIC_DRAW);
        } else {
            glBufferSubData(GL_TEXTURE_BUFFER, 0, size, data);
        }
        last_uploaded_size = size;
        glBindTexture(GL_TEXTURE_BUFFER, tex);
        glTexBuffer(GL_TEXTURE_BUFFER, format, buf);
        return true;
    };

    // Ensure buffers are allocated to the correct size
    for (size_t gi = 0; gi < GeometryHandler::all_geometry_types.size(); ++gi) {
        const auto geometry_type = GeometryHandler::all_geometry_types[gi];
        const auto *vertex_data = geometry_handler.getVertexData_ptr(geometry_type);
        const auto *uv_data = geometry_handler.getUVData_ptr(geometry_type);
        const auto *face_index_data = geometry_handler.getFaceIndexData_ptr(geometry_type);
        const auto *color_data = geometry_handler.getColorData_ptr(geometry_type);
        const auto *normal_data = geometry_handler.getNormalData_ptr(geometry_type);
        const auto *vertex_normal_data = geometry_handler.getVertexNormalData_ptr(geometry_type);
        const auto *texture_flag_data = geometry_handler.getTextureFlagData_ptr(geometry_type);
        const auto *material_index_data = geometry_handler.getMaterialIndexData_ptr(geometry_type);
        const auto *texture_ID_data = geometry_handler.getTextureIDData_ptr(geometry_type);
        const auto *coordinate_flag_data = geometry_handler.getCoordinateFlagData_ptr(geometry_type);
        const auto *sky_geometry_flag_data = geometry_handler.getSkyGeometryFlagData_ptr(geometry_type);
        const auto *visible_flag_data = geometry_handler.getVisibilityFlagData_ptr(geometry_type);

        uploaded_whole.at(gi).at(0) = ensureArrayBuffer(vertex_buffer.at(gi), GL_ARRAY_BUFFER, vertex_data->size() * sizeof(GLfloat), vertex_data->data(), last_uploaded_buffer_sizes.at(gi).at(0));
        uploaded_whole.at(gi).at(1) = ensureArrayBuffer(uv_buffer.at(gi), GL_ARRAY_BUFFER, uv_data->size() * sizeof(GLfloat), uv_data->data(), last_uploaded_buffer_sizes.at(gi).at(1));
        uploaded_whole.at(gi).at(2) = ensureArrayBuffer(vertex_normal_buffer.at(gi), GL_ARRAY_BUFFER, vertex_normal_data->size() * sizeof(GLfloat), vertex_normal_data->data(), last_uploaded_buffer_sizes.at(gi).at(2));
        uploaded_whole.at(gi).at(3) = ensureArrayBuffer(face_index_buffer.at(gi), GL_ARRAY_BUFFER, face_index_data->size() * sizeof(GLint), face_index_data->data(), last_uploaded_buffer_sizes.at(gi).at(3));
        uploaded_whole.at(gi).at(4) = ensureTextureBuffer(color_buffer.at(gi), color_texture_object.at(gi), GL_RGBA32F, color_data->size() * sizeof(GLfloat), color_data->data(), last_uploaded_buffer_sizes.at(gi).at(4));
        uploaded_whole.at(gi).at(5) = ensureTextureBuffer(normal_buffer.at(gi), normal_texture_object.at(gi), GL_RGB32F, normal_data->size() * sizeof(GLfloat), normal_data->data(), last_uploaded_buffer_sizes.at(gi).at(5));
        uploaded_whole.at(gi).at(6) = ensureTextureBuffer(texture_flag_buffer.at(gi), texture_flag_texture_object.at(gi), GL_R32I, texture_flag_data->size() * sizeof(GLint), texture_flag_data->data(), last_uploaded_buffer_sizes.at(gi).at(6));
        uploaded_whole.at(gi).at(7) = ensureTextureBuffer(material_index_buffer.at(gi), material_index_texture_object.at(gi), GL_R32I, material_index_data->size() * sizeof(GLint), material_index_data->data(), last_uploaded_buffer_sizes.at(gi).at(7));
        uploaded_whole.at(gi).at(8) = ensureTextureBuffer(texture_ID_buffer.at(gi), texture_ID_texture_object.at(gi), GL_R32I, texture_ID_data->size() * sizeof(GLint), texture_ID_data->data(), last_uploaded_buffer_sizes.at(gi).at(8));
        uploaded_whole.at(gi).at(9) = ensureTextureBuffer(coordinate_flag_buffer.at(gi), coordinate_flag_texture_object.at(gi), GL_R32I, coordinate_flag_data->size() * sizeof(GLint), coordinate_flag_data->data(), last_uploaded_buffer_sizes.at(gi).at(9));
        uploaded_whole.at(gi).at(10) = ensureTextureBuffer(sky_geometry_flag_buffer.at(gi), sky_geometry_flag_texture_object.at(gi), GL_R8I, sky_geometry_flag_data->size() * sizeof(GLbyte), sky_geometry_flag_data->data(), last_uploaded_buffer_sizes.at(gi).at(10));
        uploaded_whole.at(gi).at(11) = ensureTextureBuffer(hidden_flag_buffer.at(gi), hidden_flag_texture_object.at(gi), GL_R8I, visible_flag_data->size() * sizeof(GLbyte), visible_flag_data->data(), last_uploaded_buffer_sizes.at(gi).at(11));

        glBindBuffer(GL_ARRAY_BUFFER, 0);
        glBindTexture(GL_TEXTURE_BUFFER, 0);
    }

    // Upload what changed. Each primitive owns one slice of each of the twelve buffers of its
    // geometry type. Uploading those slices one primitive at a time issued twelve glBufferSubData
    // calls per primitive, each a few bytes: moving one plant of 2900 primitives cost ~35000 calls
    // and about 220 ms, nearly all of it driver overhead, against ~10 ms for a frame in which
    // nothing changed. A plant's primitives were added together and sit next to each other in the
    // buffers, so the slices are gathered per buffer, sorted, and merged into runs, and each run is
    // uploaded once. Runs separated by a small gap are merged too: the CPU-side arrays are the
    // source of truth for every primitive, so re-sending a few unchanged bytes is harmless and much
    // cheaper than another call.
    //
    // No glTexBuffer is needed after these uploads. A texture buffer object is a view of its buffer,
    // not a copy, and the loop above has already (re)attached every texture buffer on this call.
    constexpr size_t buffer_count = 12;
    constexpr GLsizeiptr merge_gap_bytes = 16384;
    struct Slice {
        size_t begin; // in elements of the buffer's data array
        size_t end;
    };
    std::array<std::array<std::vector<Slice>, buffer_count>, GeometryHandler::all_geometry_types.size()> slices;

    bool rect_dirty = false;
    for (size_t UUID: dirty) {
        if (!geometry_handler.doesGeometryExist(UUID)) {
            continue;
        }

        const auto &index_map = geometry_handler.getIndexMap(UUID);
        const auto geometry_type = index_map.geometry_type;
        const size_t i = std::find(GeometryHandler::all_geometry_types.begin(), GeometryHandler::all_geometry_types.end(), geometry_type) - GeometryHandler::all_geometry_types.begin();
        const size_t vcount = GeometryHandler::getVertexCount(geometry_type);

        // In the order of last_uploaded_buffer_sizes: vertex, uv, vertex normal, face index, color,
        // normal, texture flag, material index, texture ID, coordinate flag, sky flag, visibility.
        const std::array<size_t, buffer_count> begins = {index_map.vertex_index,         index_map.uv_index,           index_map.vertex_normal_index,   index_map.face_index_index,
                                                         index_map.color_index,          index_map.normal_index,       index_map.texture_flag_index,    index_map.material_index_index,
                                                         index_map.texture_ID_index,     index_map.coordinate_flag_index, index_map.sky_geometry_flag_index, index_map.visible_index};
        const std::array<size_t, buffer_count> lengths = {3 * vcount, 2 * vcount, 3 * vcount, vcount, 4, 3, 1, 1, 1, 1, 1, 1};
        for (size_t b = 0; b < buffer_count; ++b) {
            if (!uploaded_whole.at(i).at(b)) {
                slices.at(i).at(b).push_back({begins.at(b), begins.at(b) + lengths.at(b)});
            }
        }

        if (geometry_type == GeometryHandler::GEOMETRY_TYPE_RECTANGLE) {
            rect_dirty = true;
        }
    }

    auto uploadSlices = [&](GLuint buf, std::vector<Slice> &runs, const void *data, size_t element_size) {
        if (runs.empty()) {
            return;
        }
        std::sort(runs.begin(), runs.end(), [](const Slice &a, const Slice &b) { return a.begin < b.begin; });
        const size_t gap_elements = std::max<size_t>(1, merge_gap_bytes / element_size);
        const auto *bytes = static_cast<const char *>(data);
        glBindBuffer(GL_ARRAY_BUFFER, buf);
        Slice run = runs.front();
        auto send = [&](const Slice &s) {
            glBufferSubData(GL_ARRAY_BUFFER, GLintptr(s.begin * element_size), GLsizeiptr((s.end - s.begin) * element_size), bytes + s.begin * element_size);
            partial_uploads_last_transfer++;
        };
        for (size_t k = 1; k < runs.size(); ++k) {
            if (runs[k].begin <= run.end + gap_elements) {
                run.end = std::max(run.end, runs[k].end);
            } else {
                send(run);
                run = runs[k];
            }
        }
        send(run);
    };

    for (size_t i = 0; i < GeometryHandler::all_geometry_types.size(); ++i) {
        const auto geometry_type = GeometryHandler::all_geometry_types[i];
        auto &s = slices.at(i);
        uploadSlices(vertex_buffer.at(i), s.at(0), geometry_handler.getVertexData_ptr(geometry_type)->data(), sizeof(GLfloat));
        uploadSlices(uv_buffer.at(i), s.at(1), geometry_handler.getUVData_ptr(geometry_type)->data(), sizeof(GLfloat));
        uploadSlices(vertex_normal_buffer.at(i), s.at(2), geometry_handler.getVertexNormalData_ptr(geometry_type)->data(), sizeof(GLfloat));
        uploadSlices(face_index_buffer.at(i), s.at(3), geometry_handler.getFaceIndexData_ptr(geometry_type)->data(), sizeof(GLint));
        uploadSlices(color_buffer.at(i), s.at(4), geometry_handler.getColorData_ptr(geometry_type)->data(), sizeof(GLfloat));
        uploadSlices(normal_buffer.at(i), s.at(5), geometry_handler.getNormalData_ptr(geometry_type)->data(), sizeof(GLfloat));
        uploadSlices(texture_flag_buffer.at(i), s.at(6), geometry_handler.getTextureFlagData_ptr(geometry_type)->data(), sizeof(GLint));
        uploadSlices(material_index_buffer.at(i), s.at(7), geometry_handler.getMaterialIndexData_ptr(geometry_type)->data(), sizeof(GLint));
        uploadSlices(texture_ID_buffer.at(i), s.at(8), geometry_handler.getTextureIDData_ptr(geometry_type)->data(), sizeof(GLint));
        uploadSlices(coordinate_flag_buffer.at(i), s.at(9), geometry_handler.getCoordinateFlagData_ptr(geometry_type)->data(), sizeof(GLint));
        uploadSlices(sky_geometry_flag_buffer.at(i), s.at(10), geometry_handler.getSkyGeometryFlagData_ptr(geometry_type)->data(), sizeof(GLbyte));
        uploadSlices(hidden_flag_buffer.at(i), s.at(11), geometry_handler.getVisibilityFlagData_ptr(geometry_type)->data(), sizeof(GLbyte));
    }
    glBindBuffer(GL_ARRAY_BUFFER, 0);

    if (rect_dirty) {
        size_t rectangle_count = geometry_handler.getRectangleCount();

        rectangle_vertex_group_firsts.resize(rectangle_count);
        rectangle_vertex_group_counts.resize(rectangle_count, 4);
        for (int j = 0; j < rectangle_count; ++j) {
            rectangle_vertex_group_firsts[j] = j * 4;
        }
    }

    if (textures_dirty || texArray == 0) {
        transferTextureData();
        textures_dirty = false;
    }
    if (normal_map_layers != normal_map_layers_uploaded || normal_map_array == 0) {
        transferNormalMapData();
    }

    geometry_handler.clearDirtyUUIDs();

    assert(checkerrors());
}

void Visualizer::transferTextureData() {

    // Glyphs are drawn with linear filtering so that the antialiased coverage mask FreeType
    // produces is interpolated rather than point sampled. The rest of the texture array keeps
    // GL_NEAREST, so this is applied through a sampler object bound only for glyph draws.
    if (glyph_sampler == 0) {
        glGenSamplers(1, &glyph_sampler);
        glSamplerParameteri(glyph_sampler, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glSamplerParameteri(glyph_sampler, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glSamplerParameteri(glyph_sampler, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glSamplerParameteri(glyph_sampler, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    }

    // The watermark is drawn well below the resolution of its source image, and point sampling a
    // minified image keeps one source texel per output pixel and discards the rest, which is what
    // makes its edges look jagged. Mipmaps are deliberately not used: every texture shares a layer
    // with the unused remainder of that layer, and glGenerateMipmap reduces the layer as a whole,
    // so each successive level would blend a texture with the region outside it.
    if (image_sampler == 0) {
        glGenSamplers(1, &image_sampler);
        glSamplerParameteri(image_sampler, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glSamplerParameteri(image_sampler, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glSamplerParameteri(image_sampler, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glSamplerParameteri(image_sampler, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    }

    const size_t layers = std::max<size_t>(1, texture_manager.size());

    // Every layer of a texture array has the same dimensions, so they are sized to the largest
    // texture present rather than to maximum_texture_size. The latter is a clamp applied to
    // oversized images when they are loaded, not a statement about what needs to be allocated:
    // using it here gave every glyph a 2048x2048 RGBA8 layer, so a colorbar's worth of text cost
    // hundreds of megabytes of VRAM to store a few kilobytes of coverage masks.
    uint2 required_layer_size = make_uint2(1, 1);
    for (const auto &[textureID, texture]: texture_manager) {
        required_layer_size.x = std::max(required_layer_size.x, texture.texture_resolution.x);
        required_layer_size.y = std::max(required_layer_size.y, texture.texture_resolution.y);
    }

    // Check if texture needs recreation (Windows requires deleting and recreating texture
    // when layer count changes due to glTexStorage3D immutable format restrictions). The storage
    // is immutable, so a layer that no longer fits forces the same reallocation.
    if (texArray == 0 || layers != texture_array_layers || required_layer_size.x != texture_array_layer_size.x || required_layer_size.y != texture_array_layer_size.y) {
        // Delete existing texture if it exists
        if (texArray != 0) {
            glDeleteTextures(1, &texArray);
        }

        // Create new texture
        glGenTextures(1, &texArray);
        glBindTexture(GL_TEXTURE_2D_ARRAY, texArray);
        glTexStorage3D(GL_TEXTURE_2D_ARRAY, 1, GL_RGBA8, required_layer_size.x, required_layer_size.y, layers);

        // Textures smaller than the layer occupy only its lower-left corner, and glTexStorage3D
        // leaves the remainder undefined. Nearest-neighbour sampling never reaches those texels
        // because the UV rescale factors stop at the texture's own edge, but a linear filter taps
        // one texel beyond it, so the array is cleared to fully transparent first. This makes the
        // region outside every texture well defined rather than whatever the driver left there.
        const std::vector<unsigned char> transparent_layer(size_t(required_layer_size.x) * size_t(required_layer_size.y) * 4, 0);
        for (size_t layer = 0; layer < layers; layer++) {
            glTexSubImage3D(GL_TEXTURE_2D_ARRAY, 0, 0, 0, GLint(layer), required_layer_size.x, required_layer_size.y, 1, GL_RGBA, GL_UNSIGNED_BYTE, transparent_layer.data());
        }

        texture_array_layers = layers;
        texture_array_layer_size = required_layer_size;
    } else {
        glBindTexture(GL_TEXTURE_2D_ARRAY, texArray);
    }

    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);

    std::vector<GLfloat> uv_rescale;
    uv_rescale.resize(texture_manager.size() * 2);

    for (const auto &[textureID, texture]: texture_manager) {
        GLenum externalFormat = 0;
        switch (texture.num_channels) {
            case 1:
                externalFormat = GL_RED;
                break;
            case 3:
                externalFormat = GL_RGB;
                break;
            case 4:
                externalFormat = GL_RGBA;
                break;
            default:
                throw std::runtime_error("unsupported channel count");
        }

        glTexSubImage3D(GL_TEXTURE_2D_ARRAY, 0, 0, 0, textureID, texture.texture_resolution.x, texture.texture_resolution.y, 1, externalFormat, GL_UNSIGNED_BYTE, texture.texture_data.data());

        // Confines sampling to the sub-rectangle this texture occupies within its layer. The
        // divisor is the layer size actually allocated above, not maximum_texture_size.
        uv_rescale.at(textureID * 2 + 0) = float(texture.texture_resolution.x) / float(texture_array_layer_size.x);
        uv_rescale.at(textureID * 2 + 1) = float(texture.texture_resolution.y) / float(texture_array_layer_size.y);
    }

    glBindTexture(GL_TEXTURE_2D_ARRAY, 0);
    glUniform1i(glGetUniformLocation(primaryShader.shaderID, "textureSampler"), 0);

    glBindBuffer(GL_TEXTURE_BUFFER, uv_rescale_buffer);
    glBufferData(GL_TEXTURE_BUFFER, uv_rescale.size() * sizeof(GLfloat), uv_rescale.data(), GL_STATIC_DRAW);
    glBindTexture(GL_TEXTURE_BUFFER, uv_rescale_texture_object);
    glTexBuffer(GL_TEXTURE_BUFFER, GL_RG32F, uv_rescale_buffer);
    glBindBuffer(GL_TEXTURE_BUFFER, 0);
}


void Visualizer::transferNormalMapData() {

    // Every layer of an array has the same size, so all maps are resampled to the largest map's size (clamped to the maximum texture size). Each map then
    // fills its layer, which is what lets the shader sample it with the primitive's (u,v) directly and lets mipmaps be generated without blending a map with
    // texels outside it. With no maps, a one-texel layer holding the flat normal keeps the sampler bound to a complete texture.
    uint2 layer_size = make_uint2(1, 1);
    for (const auto &map: normal_map_layers) {
        layer_size.x = std::max(layer_size.x, std::min<uint>(uint(map->resolution.x), maximum_texture_size.x));
        layer_size.y = std::max(layer_size.y, std::min<uint>(uint(map->resolution.y), maximum_texture_size.y));
    }
    const size_t layer_count = std::max<size_t>(1, normal_map_layers.size());
    // Every layer takes the largest map's size, so many small maps beside one large one would take far more memory than the maps themselves. The layers are
    // shrunk, keeping their aspect ratio, until the array (with its mipmaps) fits a 256 MiB budget; the radiation model keeps every map at full resolution.
    const double budget_bytes = 256.0 * 1024.0 * 1024.0;
    const double array_bytes = double(layer_size.x) * double(layer_size.y) * 2.0 * double(layer_count) * 4.0 / 3.0;
    if (array_bytes > budget_bytes) {
        const double shrink = std::sqrt(budget_bytes / array_bytes);
        const uint2 full_size = layer_size;
        layer_size.x = std::max(1u, uint(double(layer_size.x) * shrink));
        layer_size.y = std::max(1u, uint(double(layer_size.y) * shrink));
        if (message_flag) {
            std::cout << "WARNING (Visualizer::transferNormalMapData): The " << layer_count << " normal and bump maps in the scene would take " << int(array_bytes / (1024.0 * 1024.0)) << " MiB at " << full_size.x << " x " << full_size.y
                      << " texels each, so they are drawn at " << layer_size.x << " x " << layer_size.y << " (the radiation model uses them at full resolution). Use fewer distinct maps, or maps of similar size, to keep their detail." << std::endl;
        }
    }

    GLint max_layers = 0;
    glGetIntegerv(GL_MAX_ARRAY_TEXTURE_LAYERS, &max_layers);
    if (max_layers > 0 && layer_count > size_t(max_layers)) {
        helios_runtime_error("ERROR (Visualizer::transferNormalMapData): The scene uses " + std::to_string(layer_count) + " distinct normal or bump maps, but this OpenGL implementation holds at most " + std::to_string(max_layers) +
                             " layers in a texture array. Share maps between materials (the same file, strength and green flip) to reduce the count.");
    }

    GLsizei mip_levels = 1;
    for (uint extent = std::max(layer_size.x, layer_size.y); extent > 1; extent /= 2) {
        mip_levels++;
    }

    // Immutable storage is recreated whenever the set of maps changes, which happens only when materials change
    if (normal_map_array != 0) {
        glDeleteTextures(1, &normal_map_array);
    }
    glGenTextures(1, &normal_map_array);
    glBindTexture(GL_TEXTURE_2D_ARRAY, normal_map_array);
    glTexStorage3D(GL_TEXTURE_2D_ARRAY, mip_levels, GL_RG8, GLsizei(layer_size.x), GLsizei(layer_size.y), GLsizei(layer_count));
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);

    // Rows are uploaded from the top of the image, as color textures are, because the shader's t coordinate is 1 - v
    std::vector<unsigned char> layer_texels(size_t(layer_size.x) * size_t(layer_size.y) * 2, 128);
    for (size_t layer = 0; layer < normal_map_layers.size(); layer++) {
        const helios::NormalMapTexels &map = *normal_map_layers[layer];
        for (uint row = 0; row < layer_size.y; row++) {
            for (uint column = 0; column < layer_size.x; column++) {
                // The layer texel centred at (u, v) takes the map's value there in the texel convention every Helios consumer of the map uses (that of masks and the
                // radiation model, see NormalMapTexels::sampleBilinear()), so that relief lines up between visualizer and radiation camera images
                const vec2 uv = make_vec2((float(column) + 0.5f) / float(layer_size.x), 1.f - (float(row) + 0.5f) / float(layer_size.y));
                const vec3 normal = map.sampleBilinear(uv);
                const size_t index = 2 * (size_t(row) * layer_size.x + column);
                layer_texels[index] = static_cast<unsigned char>(std::lround(std::clamp(normal.x * 0.5f + 0.5f, 0.f, 1.f) * 255.f));
                layer_texels[index + 1] = static_cast<unsigned char>(std::lround(std::clamp(normal.y * 0.5f + 0.5f, 0.f, 1.f) * 255.f));
            }
        }
        glTexSubImage3D(GL_TEXTURE_2D_ARRAY, 0, 0, 0, GLint(layer), GLsizei(layer_size.x), GLsizei(layer_size.y), 1, GL_RG, GL_UNSIGNED_BYTE, layer_texels.data());
    }
    if (normal_map_layers.empty()) {
        const unsigned char flat[2] = {128, 128};
        glTexSubImage3D(GL_TEXTURE_2D_ARRAY, 0, 0, 0, 0, 1, 1, 1, GL_RG, GL_UNSIGNED_BYTE, flat);
    }
    glGenerateMipmap(GL_TEXTURE_2D_ARRAY);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    // Anisotropic filtering, at the largest anisotropy the driver supports. A surface seen at a slant has a pixel footprint much longer along the view than
    // across it, and trilinear filtering picks the mip level from the long side, so it averages the map across the view as well. A normal map's tilts point
    // every way and cancel when averaged, so its relief faded to a flat surface over distant or oblique ground however strong the map. Anisotropic filtering
    // picks the level from the short side and averages only along the long one. It is an OpenGL 4.6 core feature and an extension before that, which
    // practically every driver offers; a driver without it keeps trilinear filtering, and says so.
    if (GLEW_ARB_texture_filter_anisotropic || GLEW_EXT_texture_filter_anisotropic) {
        GLfloat max_anisotropy = 1.f;
        glGetFloatv(GL_MAX_TEXTURE_MAX_ANISOTROPY, &max_anisotropy);
        glTexParameterf(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAX_ANISOTROPY, max_anisotropy);
    } else if (message_flag && !normal_map_layers.empty()) {
        std::cout << "WARNING (Visualizer::transferNormalMapData): This OpenGL driver does not support anisotropic texture filtering, so normal and bump maps are "
                     "drawn with trilinear filtering, and their relief fades over distant or obliquely viewed surfaces."
                  << std::endl;
    }
    glBindTexture(GL_TEXTURE_2D_ARRAY, 0);

    normal_map_layers_uploaded = normal_map_layers;
}

void Visualizer::bindShadowMap() const {
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D_ARRAY, depthTexture != 0 ? depthTexture : shadow_map_placeholder_texture);
    glUniform1i(primaryShader.shadowmapUniform, 1);
    // The samplers of the light source shadow maps are assigned units 14 and 15 when each shader is initialized. Unit 15 reads the same texture as plain
    // depths, through the sampler object bound to it in initialize().
    const GLuint light_source_shadows = light_source_shadow_texture != 0 ? light_source_shadow_texture : shadow_map_placeholder_texture;
    glActiveTexture(GL_TEXTURE14);
    glBindTexture(GL_TEXTURE_2D_ARRAY, light_source_shadows);
    glActiveTexture(GL_TEXTURE15);
    glBindTexture(GL_TEXTURE_2D_ARRAY, light_source_shadows);
    glBindSampler(15, light_source_shadow_depth_sampler);
    glActiveTexture(GL_TEXTURE0);
}

void Visualizer::renderShadowCascades() {
    computeShadowCascades();

    glBindFramebuffer(GL_FRAMEBUFFER, framebufferID);
    glViewport(0, 0, shadow_buffer_size.x, shadow_buffer_size.y);

    // The shadow map must not stay bound for sampling while it is being rendered into
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D_ARRAY, shadow_map_placeholder_texture);
    glActiveTexture(GL_TEXTURE0);

    depthShader.useShader();
    depthShader.enableTextureMaps();
    depthShader.enableTextureMasks();

    for (int cascade = 0; cascade < shadow_cascade_count; cascade++) {
        glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, depthTexture, 0, cascade);
        glClear(GL_DEPTH_BUFFER_BIT);
        // A zero far depth means the cascade is unused (no shadow-casting geometry); the shader never samples it.
        if (shadow_cascade_far_depths[cascade] > 0.f) {
            depthShader.setTransformationMatrix(shadow_cascade_light_matrices[cascade]);
            render(true);
        }
    }

    assert(checkerrors());
}

void Visualizer::setShadowCascadeUniforms(const Shader &shader) const {
    const glm::vec3 camera_forward = glm::normalize(glm_vec3(camera_lookat_center) - glm_vec3(camera_eye_location));
    shader.setShadowCascades(shadow_cascade_lookup_matrices.data(), shadow_cascade_far_depths.data(), shadow_cascade_texel_sizes.data(), shadow_cascade_count, camera_forward);
}

namespace {

    //! Rotate a vector about the x-, y- and then z-axis by angles in radians, each following the right-hand rule
    /**
     * This is the convention of the rotation of a rectangle or disk source in the radiation model.
     */
    helios::vec3 rotateAboutXYZ(const helios::vec3 &v, const helios::vec3 &rotation_rad) {
        const float cx = std::cos(rotation_rad.x), sx = std::sin(rotation_rad.x);
        const float cy = std::cos(rotation_rad.y), sy = std::sin(rotation_rad.y);
        const float cz = std::cos(rotation_rad.z), sz = std::sin(rotation_rad.z);
        const helios::vec3 about_x = helios::make_vec3(v.x, cx * v.y - sx * v.z, sx * v.y + cx * v.z);
        const helios::vec3 about_y = helios::make_vec3(cy * about_x.x + sy * about_x.z, about_x.y, -sy * about_x.x + cy * about_x.z);
        return helios::make_vec3(cz * about_y.x - sz * about_y.y, sz * about_y.x + cz * about_y.y, about_y.z);
    }

} // namespace

void Visualizer::renderDepthPrepass() const {
    if (!depth_prepass_enabled || primaryLightingModel == LIGHTING_NONE) {
        return;
    }
    // Polygon smoothing, where a driver applies it (it is ignored in a multisampled framebuffer), draws the edge of a surface as fragments that are
    // blended with what is behind them. render(true) below suspends it, and would record depths that hide what those fragments are blended with.
    GLint sample_buffers = 0;
    glGetIntegerv(GL_SAMPLE_BUFFERS, &sample_buffers);
    if (sample_buffers == 0 && glIsEnabled(GL_POLYGON_SMOOTH)) {
        return;
    }

    depthPrepassShader.useShader();
    depthPrepassShader.setTransformationMatrix(perspectiveTransformationMatrix);
    depthPrepassShader.setViewMatrix(cameraViewMatrix);
    depthPrepassShader.setProjectionMatrix(cameraProjectionMatrix);
    depthPrepassShader.enableTextureMaps();
    depthPrepassShader.enableTextureMasks();

    // Depth only. render(true) draws the triangles and the opaque rectangles, which are what can hide other geometry; the shader leaves out the fragments
    // of those that the color pass blends.
    glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
    render(true);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    depth_prepass_count++;

    primaryShader.useShader();
    assert(checkerrors());
}

void Visualizer::uploadFrameUniforms(const Shader &shader) const {
    setShadowCascadeUniforms(shader);
    shader.setLightDirection(light_direction);
    shader.setLightColor(light_color);
    shader.setLightingModel(primaryLightingModel);
    shader.setLightIntensity(lightintensity);
    shader.setColorBoost(colorboost);
    shader.setLinearPipeline(linear_pipeline_enabled);
    shader.setExposure(exposure);
    shader.setCameraPositionUniform(camera_eye_location);
    shader.setPhongMaterial(phong_material.ambient, phong_material.diffuse, phong_material.specular_roughness, phong_material.specular_n);
    shader.setAmbientColors(ambient_sky_color, ambient_ground_color);
    shader.setSmoothShading(smooth_shading_enabled);
    shader.setPhongMaterialTable(phong_material_table_size);
    shader.setNormalMapsEnabled(normal_maps_enabled && !normal_map_layers_uploaded.empty());

    // Light sources that are on, packed as the shader reads them. One that is off is not sent at all, and none is where there is no lighting to add to. A
    // sphere has no orientation, so its axes are left as the coordinate axes.
    const std::vector<const LightSource *> shading_light_sources = getShadingLightSources(); // no more than the arrays hold
    std::array<float, 4 * max_light_sources> position_type{};
    std::array<float, 4 * max_light_sources> axis_u{};
    std::array<float, 4 * max_light_sources> axis_v{};
    std::array<float, 3 * max_light_sources> radiance{};
    size_t light_index = 0;
    for (const LightSource *light: shading_light_sources) {
        const LightSource &light_source = *light;
        const helios::vec3 rotation = light_source.type == LIGHT_SOURCE_SPHERE ? helios::make_vec3(0, 0, 0) : light_source.rotation;
        const helios::vec3 local_x = rotateAboutXYZ(helios::make_vec3(1, 0, 0), rotation);
        const helios::vec3 local_y = rotateAboutXYZ(helios::make_vec3(0, 1, 0), rotation);
        const helios::vec2 half_extent = light_source.type == LIGHT_SOURCE_RECTANGLE ? 0.5f * light_source.size : helios::make_vec2(light_source.radius, light_source.radius);

        position_type[4 * light_index + 0] = light_source.position.x;
        position_type[4 * light_index + 1] = light_source.position.y;
        position_type[4 * light_index + 2] = light_source.position.z;
        position_type[4 * light_index + 3] = static_cast<float>(light_source.type);
        axis_u[4 * light_index + 0] = local_x.x;
        axis_u[4 * light_index + 1] = local_x.y;
        axis_u[4 * light_index + 2] = local_x.z;
        axis_u[4 * light_index + 3] = half_extent.x;
        axis_v[4 * light_index + 0] = local_y.x;
        axis_v[4 * light_index + 1] = local_y.y;
        axis_v[4 * light_index + 2] = local_y.z;
        axis_v[4 * light_index + 3] = half_extent.y;
        radiance[3 * light_index + 0] = light_source.color.r * light_source.intensity;
        radiance[3 * light_index + 1] = light_source.color.g * light_source.intensity;
        radiance[3 * light_index + 2] = light_source.color.b * light_source.intensity;
        light_index++;
    }
    shader.setLightSources(static_cast<int>(light_index), position_type.data(), axis_u.data(), axis_v.data(), radiance.data());

    // Where each of those light sources' shadow maps is, in the same order. A source has none unless shadows are being drawn, it casts them, and its map
    // has been drawn with something in it.
    std::array<float, 3 * max_light_sources> shadow_parameters{};
    light_index = 0;
    for (const LightSource *light: shading_light_sources) {
        const LightSource &light_source = *light;
        const bool has_shadow_map =
                primaryLightingModel == LIGHTING_PHONG_SHADOWED && light_source.casts_shadows && light_source_shadow_texture != 0 && light_source.shadow_slot >= 0 && light_source.shadow_map_drawn && light_source.shadow_map_far_distance > 0.f;
        shadow_parameters[3 * light_index + 0] = has_shadow_map ? static_cast<float>(6 * light_source.shadow_slot) : -1.f;
        shadow_parameters[3 * light_index + 1] = light_source.shadow_map_far_distance;
        shadow_parameters[3 * light_index + 2] = light_source_shadow_texture_resolution > 0 ? 2.f / static_cast<float>(light_source_shadow_texture_resolution) : 0.f;
        light_index++;
    }
    shader.setLightSourceShadows(static_cast<int>(light_index), shadow_parameters.data());
}

std::vector<const Visualizer::LightSource *> Visualizer::getShadingLightSources() const {
    std::vector<const LightSource *> shading_light_sources;
    if (primaryLightingModel == LIGHTING_NONE) {
        return shading_light_sources;
    }
    for (const auto &[light_ID, light_source]: light_sources) {
        if (light_source.enabled) {
            shading_light_sources.push_back(&light_source);
        }
    }
    if (shading_light_sources.size() > max_light_sources) {
        helios_runtime_error("ERROR (Visualizer): " + std::to_string(shading_light_sources.size()) + " light sources are on, but at most " + std::to_string(max_light_sources) +
                             " can light the OpenGL view. Turn some off with Visualizer::disableLightSource(), or render the scene with Visualizer::renderPathTraced(), which takes any number.");
    }
    return shading_light_sources;
}

void Visualizer::renderLightSourceShadowMaps() {
    static_cast<void>(getShadingLightSources()); // raises an error for too many before memory is taken for their shadow maps

    // The light sources whose shadow maps are drawn this frame are those that are on and cast shadows. One that casts shadows but is off keeps the place
    // in the texture that it has, with its map as it was last drawn, so that turning it on again draws nothing if nothing has changed meanwhile.
    std::vector<LightSource *> shadow_casting_light_sources;
    uint slots_held_by_disabled_light_sources = 0;
    for (auto &[light_ID, light_source]: light_sources) {
        if (!light_source.casts_shadows) {
            // Gives its slot up for another light source
            light_source.shadow_slot = -1;
            light_source.shadow_map_drawn = false;
        } else if (light_source.enabled) {
            shadow_casting_light_sources.push_back(&light_source);
        } else if (light_source.shadow_slot >= 0) {
            slots_held_by_disabled_light_sources++;
        }
    }
    if (shadow_casting_light_sources.empty()) {
        return;
    }
    // Light sources that are off keep their maps only while all of them fit in what the most that can be on would take: any number can exist, and a
    // texture that grew with them would have no bound
    if (shadow_casting_light_sources.size() + slots_held_by_disabled_light_sources > max_light_sources) {
        for (auto &[light_ID, light_source]: light_sources) {
            if (!light_source.enabled) {
                light_source.shadow_slot = -1;
                light_source.shadow_map_drawn = false;
            }
        }
        slots_held_by_disabled_light_sources = 0;
    }

    // The texture has six layers for each light source with a shadow map. It is replaced when there are more of them than it has room for, or when the
    // resolution asked for has changed, and every map must then be drawn again.
    const uint slots_needed = static_cast<uint>(shadow_casting_light_sources.size()) + slots_held_by_disabled_light_sources;
    if (light_source_shadow_texture == 0 || light_source_shadow_slot_count < slots_needed || light_source_shadow_texture_resolution != light_source_shadow_resolution) {
        createLightSourceShadowFramebuffer(slots_needed); // leaves every light source without a slot or a drawn map
    }

    // A light source keeps its slot from frame to frame, so that its map need not be drawn again. One without a slot takes the first that is free.
    std::vector<bool> slot_taken(light_source_shadow_slot_count, false);
    for (const auto &[light_ID, light_source]: light_sources) {
        if (light_source.shadow_slot >= 0) {
            slot_taken.at(light_source.shadow_slot) = true;
        }
    }
    for (LightSource *light_source: shadow_casting_light_sources) {
        if (light_source->shadow_slot < 0) {
            const auto free_slot = std::find(slot_taken.begin(), slot_taken.end(), false);
            if (free_slot == slot_taken.end()) {
                helios_runtime_error("ERROR (Visualizer::renderLightSourceShadowMaps): No free slot in the light source shadow texture, which has " + std::to_string(light_source_shadow_slot_count) + " for " +
                                     std::to_string(shadow_casting_light_sources.size()) + " light sources that cast shadows. This is an internal error in the Visualizer plug-in.");
            }
            *free_slot = true;
            light_source->shadow_slot = static_cast<int>(free_slot - slot_taken.begin());
            light_source->shadow_map_drawn = false;
        }
    }

    updateShadowCasterBounds();
    const std::array<helios::vec3, 8> caster_corners = {
            helios::make_vec3(shadow_caster_bounds_min.x, shadow_caster_bounds_min.y, shadow_caster_bounds_min.z), helios::make_vec3(shadow_caster_bounds_max.x, shadow_caster_bounds_min.y, shadow_caster_bounds_min.z),
            helios::make_vec3(shadow_caster_bounds_min.x, shadow_caster_bounds_max.y, shadow_caster_bounds_min.z), helios::make_vec3(shadow_caster_bounds_max.x, shadow_caster_bounds_max.y, shadow_caster_bounds_min.z),
            helios::make_vec3(shadow_caster_bounds_min.x, shadow_caster_bounds_min.y, shadow_caster_bounds_max.z), helios::make_vec3(shadow_caster_bounds_max.x, shadow_caster_bounds_min.y, shadow_caster_bounds_max.z),
            helios::make_vec3(shadow_caster_bounds_min.x, shadow_caster_bounds_max.y, shadow_caster_bounds_max.z), helios::make_vec3(shadow_caster_bounds_max.x, shadow_caster_bounds_max.y, shadow_caster_bounds_max.z)};

    const size_t caster_revision = geometry_handler.getShadowCasterRevision();
    bool pass_is_set_up = false;

    for (LightSource *light_source: shadow_casting_light_sources) {
        // The map does not depend on the camera: it is current for as long as the light source, the geometry that casts shadows and the textures that may
        // mask that geometry are what it was drawn from
        if (light_source->shadow_map_drawn && light_source->shadow_map_shape_revision == light_source->shape_revision && light_source->shadow_map_caster_revision == caster_revision && light_source->shadow_map_texture_revision == texture_revision) {
            continue;
        }

        if (!pass_is_set_up) {
            glBindFramebuffer(GL_FRAMEBUFFER, light_source_shadow_framebuffer);
            glViewport(0, 0, light_source_shadow_texture_resolution, light_source_shadow_texture_resolution);

            // The shadow maps must not stay bound for sampling while they are being rendered into
            glActiveTexture(GL_TEXTURE14);
            glBindTexture(GL_TEXTURE_2D_ARRAY, shadow_map_placeholder_texture);
            glActiveTexture(GL_TEXTURE15);
            glBindTexture(GL_TEXTURE_2D_ARRAY, shadow_map_placeholder_texture);
            glActiveTexture(GL_TEXTURE0);

            lightSourceShadowShader.useShader();
            lightSourceShadowShader.enableTextureMaps();
            lightSourceShadowShader.enableTextureMasks();
            pass_is_set_up = true;
        }

        const bool is_planar = light_source->type != LIGHT_SOURCE_SPHERE;
        const helios::vec3 rotation = is_planar ? light_source->rotation : helios::make_vec3(0, 0, 0);
        const std::array<helios::vec3, 3> local_axes = {rotateAboutXYZ(helios::make_vec3(1, 0, 0), rotation), rotateAboutXYZ(helios::make_vec3(0, 1, 0), rotation), rotateAboutXYZ(helios::make_vec3(0, 0, 1), rotation)};
        const helios::vec3 &center = light_source->position;

        // A stored depth of 1 stands for a distance just beyond the farthest geometry that casts shadows, so that the range of the map is all used
        float far_distance = 0.f;
        if (shadow_caster_bounds_valid) {
            for (const helios::vec3 &corner: caster_corners) {
                far_distance = std::max(far_distance, (corner - center).magnitude());
            }
            far_distance *= 1.001f;
        }

        // Geometry inside a sphere, or in or behind the emitting face of a rectangle or disk, casts no shadow (see lightSourceShadow.frag). The margin
        // takes in geometry drawn to the size of the source itself.
        float interior_extent;
        if (light_source->type == LIGHT_SOURCE_SPHERE) {
            interior_extent = 1.001f * light_source->radius;
        } else if (light_source->type == LIGHT_SOURCE_DISK) {
            interior_extent = 1e-3f * light_source->radius;
        } else {
            interior_extent = 1e-3f * 0.5f * std::max(light_source->size.x, light_source->size.y);
        }

        const GLuint program = lightSourceShadowShader.shaderID;
        glUniform3f(glGetUniformLocation(program, "lightSourcePosition"), center.x, center.y, center.z);
        glUniform3f(glGetUniformLocation(program, "lightSourceNormal"), local_axes[2].x, local_axes[2].y, local_axes[2].z);
        glUniform1i(glGetUniformLocation(program, "lightSourceIsPlanar"), is_planar ? 1 : 0);
        glUniform1f(glGetUniformLocation(program, "lightSourceInteriorExtent"), interior_extent);
        glUniform1f(glGetUniformLocation(program, "lightSourceFarDistance"), far_distance);

        // The six faces of a cube whose axes are the local axes of the source, in the order +x, -x, +y, -y, +z, -z. The face along one axis is drawn with
        // the other two axes, in increasing order, as its horizontal and vertical: the fragment shader finds the face and the place on it for a direction
        // the same way (lightSourceShadowTap() in primaryShader.frag).
        for (int face = 0; face < 6; face++) {
            glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, light_source_shadow_texture, 0, 6 * light_source->shadow_slot + face);
            glClear(GL_DEPTH_BUFFER_BIT); // to a depth of 1: nothing nearer than the far distance

            const int facing_axis = face / 2;
            const float facing_sign = face % 2 == 0 ? 1.f : -1.f;
            if (far_distance <= 0.f) {
                continue; // nothing casts a shadow
            }
            if (is_planar && face == 5) {
                continue; // everything this face sees is behind the emitting face
            }
            bool geometry_on_this_side = false;
            for (const helios::vec3 &corner: caster_corners) {
                geometry_on_this_side = geometry_on_this_side || facing_sign * ((corner - center) * local_axes[facing_axis]) > 0.f;
            }
            if (!geometry_on_this_side) {
                continue;
            }

            // Clip coordinates (x, y, 0, w), with w the distance along the facing axis and x and y the distances along the other two, so that x/w and y/w
            // span -1 to 1 over the quarter-sphere of directions the face covers. The depth is written by the fragment shader, so z is left at zero,
            // which also keeps geometry of any distance from being clipped.
            const helios::vec3 &horizontal_axis = local_axes[facing_axis == 0 ? 1 : 0];
            const helios::vec3 &vertical_axis = local_axes[facing_axis == 2 ? 1 : 2];
            const helios::vec3 facing = facing_sign * local_axes[facing_axis];
            glm::mat4 face_matrix(0.f);
            auto setRowToDistanceAlong = [&](int row, const helios::vec3 &axis) {
                face_matrix[0][row] = axis.x;
                face_matrix[1][row] = axis.y;
                face_matrix[2][row] = axis.z;
                face_matrix[3][row] = -(axis * center);
            };
            setRowToDistanceAlong(0, horizontal_axis);
            setRowToDistanceAlong(1, vertical_axis);
            setRowToDistanceAlong(3, facing);
            lightSourceShadowShader.setTransformationMatrix(face_matrix);
            render(true);
            light_source_shadow_faces_drawn++;
        }

        light_source->shadow_map_far_distance = far_distance;
        light_source->shadow_map_shape_revision = light_source->shape_revision;
        light_source->shadow_map_caster_revision = caster_revision;
        light_source->shadow_map_texture_revision = texture_revision;
        light_source->shadow_map_drawn = true;
    }

    assert(checkerrors());
}

void Visualizer::render(bool shadow) const {
    size_t rectangle_ind = std::find(GeometryHandler::all_geometry_types.begin(), GeometryHandler::all_geometry_types.end(), GeometryHandler::GEOMETRY_TYPE_RECTANGLE) - GeometryHandler::all_geometry_types.begin();
    size_t triangle_ind = std::find(GeometryHandler::all_geometry_types.begin(), GeometryHandler::all_geometry_types.end(), GeometryHandler::GEOMETRY_TYPE_TRIANGLE) - GeometryHandler::all_geometry_types.begin();
    size_t point_ind = std::find(GeometryHandler::all_geometry_types.begin(), GeometryHandler::all_geometry_types.end(), GeometryHandler::GEOMETRY_TYPE_POINT) - GeometryHandler::all_geometry_types.begin();
    size_t line_ind = std::find(GeometryHandler::all_geometry_types.begin(), GeometryHandler::all_geometry_types.end(), GeometryHandler::GEOMETRY_TYPE_LINE) - GeometryHandler::all_geometry_types.begin();

    size_t triangle_count = geometry_handler.getTriangleCount();
    size_t rectangle_count = geometry_handler.getRectangleCount();
    size_t line_count = geometry_handler.getLineCount();
    size_t point_count = geometry_handler.getPointCount();

    // Look up the currently loaded shader
    GLint current_shader_program = 0;
    glGetIntegerv(GL_CURRENT_PROGRAM, &current_shader_program);

    // The annotation pass identifies each face by its geometry type as well as its face index, so it must be told which type each draw call below is drawing.
    const bool annotation_pass = annotationShader.initialized && static_cast<GLuint>(current_shader_program) == annotationShader.shaderID;

    // initialize() enables polygon smoothing for anti-aliased Visualizers, which makes the driver emit a fragment for every
    // pixel a primitive's edge touches. The color passes are unaffected, as smoothing is ignored while rendering to a
    // multisampled target. The shadow=true passes (shadow cascades, the depth map, the annotation IDs) render to
    // single-sampled framebuffers, though, where such a fragment simply overwrites the pixel, and every primitive would
    // grow by one pixel. NVIDIA drivers honor the flag there; Mesa and macOS largely ignore it.
    const bool suspend_polygon_smoothing = shadow && glIsEnabled(GL_POLYGON_SMOOTH);
    if (suspend_polygon_smoothing) {
        glDisable(GL_POLYGON_SMOOTH);
    }

    // Bind our texture array
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D_ARRAY, texArray);

    assert(checkerrors());

    glActiveTexture(GL_TEXTURE9);
    assert(checkerrors());
    glBindTexture(GL_TEXTURE_BUFFER, uv_rescale_texture_object);
    assert(checkerrors());
    glUniform1i(glGetUniformLocation(current_shader_program, "uv_rescale"), 9);

    //--- Triangles---//

    assert(checkerrors());

    if (triangle_count > 0) {
        glActiveTexture(GL_TEXTURE3);
        glBindTexture(GL_TEXTURE_BUFFER, color_texture_object.at(triangle_ind));
        // Note: Uniform location already set during shader initialization

        glActiveTexture(GL_TEXTURE4);
        glBindTexture(GL_TEXTURE_BUFFER, normal_texture_object.at(triangle_ind));
        // Note: Uniform location already set during shader initialization

        glActiveTexture(GL_TEXTURE5);
        glBindTexture(GL_TEXTURE_BUFFER, texture_flag_texture_object.at(triangle_ind));
        // Note: Uniform location already set during shader initialization

        glActiveTexture(GL_TEXTURE6);
        glBindTexture(GL_TEXTURE_BUFFER, texture_ID_texture_object.at(triangle_ind));
        // Note: Uniform location already set during shader initialization

        glActiveTexture(GL_TEXTURE7);
        glBindTexture(GL_TEXTURE_BUFFER, coordinate_flag_texture_object.at(triangle_ind));
        // Note: Uniform location already set during shader initialization

        glActiveTexture(GL_TEXTURE2);
        glBindTexture(GL_TEXTURE_BUFFER, sky_geometry_flag_texture_object.at(triangle_ind));
        // Note: Uniform location already set during shader initialization

        glActiveTexture(GL_TEXTURE8);
        glBindTexture(GL_TEXTURE_BUFFER, hidden_flag_texture_object.at(triangle_ind));
        // Note: Uniform location already set during shader initialization

        glActiveTexture(GL_TEXTURE10);
        glBindTexture(GL_TEXTURE_BUFFER, material_index_texture_object.at(triangle_ind));

        glActiveTexture(GL_TEXTURE11);
        glBindTexture(GL_TEXTURE_BUFFER, phong_material_table_texture);

        glActiveTexture(GL_TEXTURE12);
        glBindTexture(GL_TEXTURE_2D_ARRAY, normal_map_array);

        glActiveTexture(GL_TEXTURE13);
        glBindTexture(GL_TEXTURE_BUFFER, normal_map_material_table_texture);

        glBindVertexArray(primaryShader.vertex_array_IDs.at(triangle_ind));
        assert(checkerrors());
        if (annotation_pass) {
            glUniform1i(annotationShader.geometryTypeUniform, static_cast<GLint>(triangle_ind));
        }
        glDrawArrays(GL_TRIANGLES, 0, triangle_count * 3);
    }

    assert(checkerrors());

    //--- Rectangles---//

    if (rectangle_count > 0) {
        glActiveTexture(GL_TEXTURE3);
        glBindTexture(GL_TEXTURE_BUFFER, color_texture_object.at(rectangle_ind));
        // Note: Uniform location already set during shader initialization

        glActiveTexture(GL_TEXTURE4);
        glBindTexture(GL_TEXTURE_BUFFER, normal_texture_object.at(rectangle_ind));
        // Note: Uniform location already set during shader initialization

        glActiveTexture(GL_TEXTURE5);
        glBindTexture(GL_TEXTURE_BUFFER, texture_flag_texture_object.at(rectangle_ind));
        // Note: Uniform location already set during shader initialization

        glActiveTexture(GL_TEXTURE6);
        glBindTexture(GL_TEXTURE_BUFFER, texture_ID_texture_object.at(rectangle_ind));
        // Note: Uniform location already set during shader initialization

        glActiveTexture(GL_TEXTURE7);
        glBindTexture(GL_TEXTURE_BUFFER, coordinate_flag_texture_object.at(rectangle_ind));
        // Note: Uniform location already set during shader initialization

        glActiveTexture(GL_TEXTURE2);
        glBindTexture(GL_TEXTURE_BUFFER, sky_geometry_flag_texture_object.at(rectangle_ind));
        // Note: Uniform location already set during shader initialization

        glActiveTexture(GL_TEXTURE8);
        glBindTexture(GL_TEXTURE_BUFFER, hidden_flag_texture_object.at(rectangle_ind));
        // Note: Uniform location already set during shader initialization

        glActiveTexture(GL_TEXTURE10);
        glBindTexture(GL_TEXTURE_BUFFER, material_index_texture_object.at(rectangle_ind));

        glActiveTexture(GL_TEXTURE11);
        glBindTexture(GL_TEXTURE_BUFFER, phong_material_table_texture);

        glActiveTexture(GL_TEXTURE12);
        glBindTexture(GL_TEXTURE_2D_ARRAY, normal_map_array);

        glActiveTexture(GL_TEXTURE13);
        glBindTexture(GL_TEXTURE_BUFFER, normal_map_material_table_texture);

        glBindVertexArray(primaryShader.vertex_array_IDs.at(rectangle_ind));
        if (annotation_pass) {
            glUniform1i(annotationShader.geometryTypeUniform, static_cast<GLint>(rectangle_ind));
        }

        // Opaque rectangles are drawn together as indexed triangles, two per rectangle: (0,1,2) and (0,2,3), the same two triangles
        // its triangle fan makes. A glMultiDrawArrays of one fan per rectangle was issued as one draw per rectangle by the macOS
        // driver, and made a scene of patches about three times slower to render than the same number of triangles.
        std::vector<GLuint> opaque_rectangle_indices;
        struct TransparentRect {
            size_t index;
            float depth;
        };
        std::vector<TransparentRect> transparent_rects;
        //! Opaque rectangles drawn individually so that a linear-filtering sampler can be bound
        std::vector<size_t> linear_filtered_rects;

        const auto &texFlags = *geometry_handler.getTextureFlagData_ptr(GeometryHandler::GEOMETRY_TYPE_RECTANGLE);
        const auto &colors = *geometry_handler.getColorData_ptr(GeometryHandler::GEOMETRY_TYPE_RECTANGLE);
        const auto &verts = *geometry_handler.getVertexData_ptr(GeometryHandler::GEOMETRY_TYPE_RECTANGLE);
        const auto &visibilityFlags = *geometry_handler.getVisibilityFlagData_ptr(GeometryHandler::GEOMETRY_TYPE_RECTANGLE);

        opaque_rectangle_indices.reserve(6 * rectangle_count);
        transparent_rects.reserve(rectangle_count);

        for (size_t i = 0; i < rectangle_count; ++i) {
            // Skip invisible rectangles
            if (!visibilityFlags.at(i)) {
                continue;
            }

            bool isGlyph = texFlags.at(i) == 3;
            float alpha = colors.at(i * 4 + 3);
            // Alpha-blended image overlays are translucent at their edges, so like glyphs they are
            // held out of the batched opaque draw. They are also drawn with linear filtering,
            // which the rest of the batch must not use: everything else textured is alpha-masked
            // against a fixed threshold, and interpolating those samples moves where that
            // threshold falls and would alter leaf and bark cutouts.
            const bool isBlendedImage = texFlags.at(i) == 4;
            if (isBlendedImage) {
                linear_filtered_rects.push_back(i);
            } else if (!isGlyph && alpha >= 1.f) {
                const GLuint first_vertex = static_cast<GLuint>(i * 4);
                opaque_rectangle_indices.insert(opaque_rectangle_indices.end(), {first_vertex, first_vertex + 1, first_vertex + 2, first_vertex, first_vertex + 2, first_vertex + 3});
            } else {
                glm::vec3 center(0.f);
                for (int j = 0; j < 4; ++j) {
                    center.x += verts.at(i * 12 + j * 3 + 0);
                    center.y += verts.at(i * 12 + j * 3 + 1);
                    center.z += verts.at(i * 12 + j * 3 + 2);
                }
                center /= 4.f;
                glm::vec4 viewPos = cameraViewMatrix * glm::vec4(center, 1.f);
                transparent_rects.push_back({i, viewPos.z});
            }
        }

        if (!opaque_rectangle_indices.empty()) {
            if (rectangle_element_buffer == 0) {
                glGenBuffers(1, &rectangle_element_buffer);
            }
            // The element buffer binding is part of the vertex array object, which is bound above
            glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, rectangle_element_buffer);
            // The list is the same from one pass and frame to the next unless rectangles were added, deleted, hidden or recolored
            if (opaque_rectangle_indices != rectangle_element_indices_uploaded) {
                glBufferData(GL_ELEMENT_ARRAY_BUFFER, GLsizeiptr(opaque_rectangle_indices.size() * sizeof(GLuint)), opaque_rectangle_indices.data(), GL_DYNAMIC_DRAW);
                rectangle_element_indices_uploaded = opaque_rectangle_indices;
            }
            glDrawElements(GL_TRIANGLES, static_cast<GLsizei>(opaque_rectangle_indices.size()), GL_UNSIGNED_INT, nullptr);
        }

        // Alpha-blended image overlays. Drawn after the opaque batch and with depth writes
        // disabled, since their edges are partially transparent: writing depth would let an edge
        // pixel occlude whatever is behind it and leave a halo. These are window-normalized
        // overlays drawn in front of the scene, so they need no depth sorting among themselves.
        if (!linear_filtered_rects.empty()) {
            glDepthMask(GL_FALSE);
            if (image_sampler != 0) {
                glBindSampler(0, image_sampler);
            }
            for (const size_t index: linear_filtered_rects) {
                glDrawArrays(GL_TRIANGLE_FAN, static_cast<GLint>(index * 4), 4);
            }
            if (image_sampler != 0) {
                glBindSampler(0, 0);
            }
            glDepthMask(GL_TRUE);
        }

        if (!transparent_rects.empty()) {
            std::sort(transparent_rects.begin(), transparent_rects.end(), [](const TransparentRect &a, const TransparentRect &b) {
                return a.depth > b.depth; // farthest first
            });

            // The annotation pass records which surface is in front rather than blending colors, so there these rectangles take part in hidden-surface removal like any other and the order they are drawn in does not matter.
            if (!annotation_pass) {
                glDepthMask(GL_FALSE);
            }
            // Glyphs need linear filtering to keep their antialiased edges smooth, while the image
            // textures interleaved with them in this list must stay point sampled. The sampler is
            // bound and unbound as the list crosses between the two rather than per draw.
            bool glyph_sampler_bound = false;
            for (const auto &tr: transparent_rects) {
                const bool needs_glyph_sampler = glyph_sampler != 0 && texFlags.at(tr.index) == 3;
                if (needs_glyph_sampler != glyph_sampler_bound) {
                    glBindSampler(0, needs_glyph_sampler ? glyph_sampler : 0);
                    glyph_sampler_bound = needs_glyph_sampler;
                }
                glDrawArrays(GL_TRIANGLE_FAN, static_cast<GLint>(tr.index * 4), 4);
            }
            if (glyph_sampler_bound) {
                glBindSampler(0, 0);
            }
            glDepthMask(GL_TRUE);
        }
    }

    assert(checkerrors());

    if (!shadow) {
        //--- Lines ---//

        if (line_count > 0) {
            // Switch to line shader which uses geometry shader for wide lines
            lineShader.useShader();
            lineShader.setTransformationMatrix(perspectiveTransformationMatrix);
            uploadFrameUniforms(lineShader);

            // Set viewport size for geometry shader
            GLint viewportSizeLoc = glGetUniformLocation(lineShader.shaderID, "viewportSize");
            glUniform2f(viewportSizeLoc, static_cast<float>(Wframebuffer), static_cast<float>(Hframebuffer));

            // Rebind texture array and uv_rescale for line shader
            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D_ARRAY, texArray);
            glActiveTexture(GL_TEXTURE9);
            glBindTexture(GL_TEXTURE_BUFFER, uv_rescale_texture_object);
            glUniform1i(glGetUniformLocation(lineShader.shaderID, "uv_rescale"), 9);

            glActiveTexture(GL_TEXTURE3);
            glBindTexture(GL_TEXTURE_BUFFER, color_texture_object.at(line_ind));
            // Note: Uniform location already set during shader initialization

            glActiveTexture(GL_TEXTURE4);
            glBindTexture(GL_TEXTURE_BUFFER, normal_texture_object.at(line_ind));
            // Note: Uniform location already set during shader initialization

            glActiveTexture(GL_TEXTURE5);
            glBindTexture(GL_TEXTURE_BUFFER, texture_flag_texture_object.at(line_ind));
            // Note: Uniform location already set during shader initialization

            glActiveTexture(GL_TEXTURE6);
            glBindTexture(GL_TEXTURE_BUFFER, texture_ID_texture_object.at(line_ind));
            // Note: Uniform location already set during shader initialization

            glActiveTexture(GL_TEXTURE7);
            glBindTexture(GL_TEXTURE_BUFFER, coordinate_flag_texture_object.at(line_ind));
            // Note: Uniform location already set during shader initialization

            glActiveTexture(GL_TEXTURE2);
            glBindTexture(GL_TEXTURE_BUFFER, sky_geometry_flag_texture_object.at(line_ind));
            // Note: Uniform location already set during shader initialization

            glActiveTexture(GL_TEXTURE8);
            glBindTexture(GL_TEXTURE_BUFFER, hidden_flag_texture_object.at(line_ind));
            // Note: Uniform location already set during shader initialization

            glActiveTexture(GL_TEXTURE10);
            glBindTexture(GL_TEXTURE_BUFFER, material_index_texture_object.at(line_ind));

            glActiveTexture(GL_TEXTURE11);
            glBindTexture(GL_TEXTURE_BUFFER, phong_material_table_texture);

            glActiveTexture(GL_TEXTURE12);
            glBindTexture(GL_TEXTURE_2D_ARRAY, normal_map_array);

            glActiveTexture(GL_TEXTURE13);
            glBindTexture(GL_TEXTURE_BUFFER, normal_map_material_table_texture);

            glBindVertexArray(lineShader.vertex_array_IDs.at(line_ind));

            // Group lines by width and render each group separately
            const std::vector<float> *size_data = geometry_handler.getSizeData_ptr(GeometryHandler::GEOMETRY_TYPE_LINE);
            if (size_data && !size_data->empty()) {
                // Create map of line width -> line indices for grouped rendering
                std::map<float, std::vector<size_t>> width_groups;
                for (size_t i = 0; i < size_data->size(); ++i) {
                    float width = size_data->at(i);
                    if (width <= 0)
                        width = 1.0f; // Default width for invalid values
                    width_groups[width].push_back(i);
                }

                // Get the uniform location for line width
                GLint lineWidthLoc = glGetUniformLocation(lineShader.shaderID, "lineWidth");

                // Render each width group separately
                for (const auto &group: width_groups) {
                    float width = group.first;
                    const std::vector<size_t> &line_indices = group.second;

                    // Set line width uniform for geometry shader
                    glUniform1f(lineWidthLoc, width);

                    // Render each line individually
                    // The geometry shader will expand each line into a quad
                    for (size_t line_idx: line_indices) {
                        glDrawArrays(GL_LINES, static_cast<GLint>(line_idx * 2), 2);
                    }
                }
            } else {
                // Fallback to default width of 1.0 if no size data available
                GLint lineWidthLoc = glGetUniformLocation(lineShader.shaderID, "lineWidth");
                glUniform1f(lineWidthLoc, 1.0f);
                glDrawArrays(GL_LINES, 0, line_count * 2);
            }

            // Switch back to primary shader for subsequent rendering
            primaryShader.useShader();
            primaryShader.setTransformationMatrix(perspectiveTransformationMatrix);
            uploadFrameUniforms(primaryShader);

            // Rebind texture array and uv_rescale for primary shader
            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D_ARRAY, texArray);
            glActiveTexture(GL_TEXTURE9);
            glBindTexture(GL_TEXTURE_BUFFER, uv_rescale_texture_object);
            glUniform1i(glGetUniformLocation(primaryShader.shaderID, "uv_rescale"), 9);
        }

        assert(checkerrors());

        //--- Points ---//

        if (point_count > 0) {
            glActiveTexture(GL_TEXTURE3);
            glBindTexture(GL_TEXTURE_BUFFER, color_texture_object.at(point_ind));
            // Note: Uniform location already set during shader initialization

            glActiveTexture(GL_TEXTURE4);
            glBindTexture(GL_TEXTURE_BUFFER, normal_texture_object.at(point_ind));
            // Note: Uniform location already set during shader initialization

            glActiveTexture(GL_TEXTURE5);
            glBindTexture(GL_TEXTURE_BUFFER, texture_flag_texture_object.at(point_ind));
            // Note: Uniform location already set during shader initialization

            glActiveTexture(GL_TEXTURE6);
            glBindTexture(GL_TEXTURE_BUFFER, texture_ID_texture_object.at(point_ind));
            // Note: Uniform location already set during shader initialization

            glActiveTexture(GL_TEXTURE7);
            glBindTexture(GL_TEXTURE_BUFFER, coordinate_flag_texture_object.at(point_ind));
            // Note: Uniform location already set during shader initialization

            glActiveTexture(GL_TEXTURE2);
            glBindTexture(GL_TEXTURE_BUFFER, sky_geometry_flag_texture_object.at(point_ind));
            // Note: Uniform location already set during shader initialization

            glActiveTexture(GL_TEXTURE8);
            glBindTexture(GL_TEXTURE_BUFFER, hidden_flag_texture_object.at(point_ind));
            // Note: Uniform location already set during shader initialization

            glActiveTexture(GL_TEXTURE10);
            glBindTexture(GL_TEXTURE_BUFFER, material_index_texture_object.at(point_ind));

            glActiveTexture(GL_TEXTURE11);
            glBindTexture(GL_TEXTURE_BUFFER, phong_material_table_texture);

            glActiveTexture(GL_TEXTURE12);
            glBindTexture(GL_TEXTURE_2D_ARRAY, normal_map_array);

            glActiveTexture(GL_TEXTURE13);
            glBindTexture(GL_TEXTURE_BUFFER, normal_map_material_table_texture);

            glBindVertexArray(primaryShader.vertex_array_IDs.at(point_ind));

            // Group points by size and render each group separately
            const std::vector<float> *size_data = geometry_handler.getSizeData_ptr(GeometryHandler::GEOMETRY_TYPE_POINT);
            if (size_data && !size_data->empty()) {
                // Create map of point size -> point indices for grouped rendering
                std::map<float, std::vector<size_t>> size_groups;
                for (size_t i = 0; i < size_data->size(); ++i) {
                    float size = size_data->at(i);
                    if (size <= 0)
                        size = 1.0f; // Default size for invalid values
                    size_groups[size].push_back(i);
                }

                // Render each size group separately
                for (const auto &group: size_groups) {
                    float size = group.first;
                    const std::vector<size_t> &point_indices = group.second;

                    glPointSize(size);

                    // For simplicity, render each point individually
                    // In a more optimized implementation, we would batch points with same size
                    for (size_t point_idx: point_indices) {
                        glDrawArrays(GL_POINTS, point_idx, 1);
                    }
                }
            } else {
                // Fallback to default behavior if no size data available
                glPointSize(point_width);
                glDrawArrays(GL_POINTS, 0, point_count);
            }
        }

        // if( !positionData["sky"].empty() ){
        //     primaryShader.setLightingModel( LIGHTING_NONE );
        //     glBindTexture(GL_TEXTURE_RECTANGLE,textureIDData["sky"].at(0));
        //     glDrawArrays(GL_TRIANGLES, triangle_size+line_size+point_size, positionData["sky"].size()/3 );
        // }
    }

    // Clean up texture units to prevent macOS OpenGL warnings
    // This helps prevent texture unit binding issues in headless mode
    glActiveTexture(GL_TEXTURE0);

    if (suspend_polygon_smoothing) {
        glEnable(GL_POLYGON_SMOOTH);
    }

    assert(checkerrors());
}

void Visualizer::plotUpdate() {
    plotUpdate(false);
}

void Visualizer::makeContextCurrent() const {
    makeContextCurrent("Visualizer::makeContextCurrent");
}

void Visualizer::prepareContextGeometry() {
    // Clears the flag first, so that a failure here leaves plotUpdate() to do the work itself
    context_geometry_prepared = false;
    buildContextGeometry_private();
    if (context != nullptr) {
        prepared_context_geometry_revision = context->getGeometryRevision();
        context_geometry_prepared = true;
    }
}

void Visualizer::plotUpdate(bool hide_window) {
    // The work of prepareContextGeometry() still stands if nothing it depends on has changed since
    const bool context_geometry_is_prepared = context_geometry_prepared && context != nullptr && context->getGeometryRevision() == prepared_context_geometry_revision && !primitiveColorsNeedUpdate && !color_primitive_set_stale;
    context_geometry_prepared = false;
    plotUpdate_private(hide_window, context_geometry_is_prepared);
}

void Visualizer::prepareFrameGeometry() {
    // Set the view to fit window
    // Only a camera nobody has set is fitted to the scene. Judging that by the default coordinates
    // alone moved a camera that had been set to them on purpose.
    if (!camera_position_set_by_user && camera_lookat_center.x == 0 && camera_lookat_center.y == 0 && camera_lookat_center.z == 0) { // default center
        if (camera_eye_location.x < 1e-4 && camera_eye_location.y < 1e-4 && camera_eye_location.z == 2.f) { // default eye position

            vec3 center_sph;
            vec3 radius;
            geometry_handler.getDomainBoundingSphere(center_sph, radius);
            float domain_bounding_radius = radius.magnitude();

            vec2 xbounds, ybounds, zbounds;
            geometry_handler.getDomainBoundingBox(xbounds, ybounds, zbounds);
            camera_lookat_center = make_vec3(0.5f * (xbounds.x + xbounds.y), 0.5f * (ybounds.x + ybounds.y), 0.5f * (zbounds.x + zbounds.y));
            camera_eye_location = camera_lookat_center + sphere2cart(make_SphericalCoord(2.f * domain_bounding_radius, 20.f * PI_F / 180.f, 0));
        }
    }

    // Apply point cloud culling for performance optimization. The camera matrices are brought up to date first, after the
    // view has been fitted above: culling against the matrices of the frame before hid or showed points one frame late.
    updatePerspectiveTransformation();
    updatePointCulling();

    // Colorbar - update with aspect ratio correction
    updateColorbar();

    // Watermark
    updateWatermark();

    // Navigation gizmo - update if camera has changed or create initial geometry if needed
    if (navigation_gizmo_enabled) {
        if (navigation_gizmo_IDs.empty() || cameraHasChanged()) {
            updateNavigationGizmo();
            previous_camera_eye_location = camera_eye_location;
            previous_camera_lookat_center = camera_lookat_center;
        }
    }

    transferBufferData();
}

void Visualizer::plotUpdate_private(bool hide_window, bool context_geometry_is_current) {
    makeContextCurrent("Visualizer::plotUpdate_private");
    // Check if window is marked for closure to prevent hanging on glfwSwapBuffers()
    if (!headless && window != nullptr && glfwWindowShouldClose(scast<GLFWwindow *>(window))) {
        return; // Don't render to a window that should be closed
    }

    if (message_flag) {
        std::cout << "Updating the plot..." << std::flush;
    }

    // Warn user if they request visible window in headless mode
    if (!hide_window && headless) {
        if (message_flag) {
            std::cout << "\nWARNING: plotUpdate(false) called in headless mode - window cannot be displayed. Use plotUpdate(true) for headless rendering." << std::endl;
        }
    }

    if (!hide_window && !headless && window != nullptr) {
        glfwShowWindow(scast<GLFWwindow *>(window));
    }

    // Update the Context geometry
    if (!context_geometry_is_current) {
        buildContextGeometry_private();
    }

    prepareFrameGeometry();

    bool shadow_flag = (primaryLightingModel == Visualizer::LIGHTING_PHONG_SHADOWED);

    if (shadow_flag) {
        createShadowFramebuffer();
    }

    if (shadow_flag) {
        renderShadowCascades();
        renderLightSourceShadowMaps();
    }

    assert(checkerrors());

    // Render to the screen or offscreen framebuffer depending on headless mode
    if (headless && offscreenFramebufferID != 0) {
        // Render into the multisampled framebuffer when one exists; it is blit-resolved into the
        // single-sampled color texture before any readback. Falls back to rendering directly into
        // the single-sampled framebuffer when anti-aliasing is off or the driver refused it.
        glBindFramebuffer(GL_FRAMEBUFFER, offscreenMultisampleFramebufferID != 0 ? offscreenMultisampleFramebufferID : offscreenFramebufferID);
        glViewport(0, 0, Wframebuffer, Hframebuffer);
    } else {
        // Render to the default framebuffer for windowed mode
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glViewport(0, 0, Wframebuffer, Hframebuffer);
    }

    if (background_is_transparent) {
        glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
    } else {
        glClearColor(backgroundColor.r, backgroundColor.g, backgroundColor.b, 1.0f);
    }

    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    primaryShader.useShader();

    updatePerspectiveTransformation();

    primaryShader.setTransformationMatrix(perspectiveTransformationMatrix);
    primaryShader.setViewMatrix(cameraViewMatrix);
    primaryShader.setProjectionMatrix(cameraProjectionMatrix);

    primaryShader.enableTextureMaps();
    primaryShader.enableTextureMasks();

    uploadFrameUniforms(primaryShader);

    bindShadowMap();

    buffers_swapped_since_render = false;
    renderDepthPrepass();
    render(false);
    color_frame_render_count++;
    // The frame on the GPU now reflects the current geometry and camera, so printWindow() can capture it without rendering again.
    // A camera moved from the keyboard below rebuilds the navigation gizmo, whose upload makes the frame out of date again.
    rendered_frame_is_current = true;

    // Start the GPU on this frame now, rather than when it is read back, so that a caller can prepare other work while it runs
    if (headless) {
        glFlush();
    }

    // Skip window-specific operations in headless mode
    if (!headless && window != nullptr) {
        glfwPollEvents();
        getViewKeystrokes(camera_eye_location, camera_lookat_center);

        // Update navigation gizmo if camera has changed
        if (navigation_gizmo_enabled && cameraHasChanged()) {
            updateNavigationGizmo();
            previous_camera_eye_location = camera_eye_location;
            previous_camera_lookat_center = camera_lookat_center;
            // Transfer updated geometry to GPU
            transferBufferData();
        }

        int width, height;
        glfwGetFramebufferSize((GLFWwindow *) window, &width, &height);
        Wframebuffer = width;
        Hframebuffer = height;

        glfwSwapBuffers((GLFWwindow *) window);
        buffers_swapped_since_render = true;
    }

    if (message_flag) {
        std::cout << "done." << std::endl;
    }
}

void Visualizer::updateDepthBuffer() {
    makeContextCurrent("Visualizer::updateDepthBuffer");
    // Update the Context geometry (if needed)
    if (true) {
        buildContextGeometry_private();
    }

    transferBufferData();

    // Render the camera-space depth pass into a dedicated framebuffer. This deliberately does
    // NOT reuse the shadow-map framebuffer: the depth map is rendered at the window resolution
    // whereas the shadow map is shadow_buffer_size, so sharing the texture meant this call
    // silently resized the shadow map and left any subsequent shadowed render sampling a
    // texture much smaller than the viewport it sets.
    if (depthbufferFramebufferID == 0) {
        glGenFramebuffers(1, &depthbufferFramebufferID);
        glGenTextures(1, &depthbufferTexture);
    }

    glBindFramebuffer(GL_FRAMEBUFFER, depthbufferFramebufferID);
    glViewport(0, 0, Wframebuffer, Hframebuffer);

    // bind depth texture, sized to the current framebuffer
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, depthbufferTexture);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT32F, Wframebuffer, Hframebuffer, 0, GL_DEPTH_COMPONENT, GL_FLOAT, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_COMPARE_MODE, GL_NONE);
    glFramebufferTexture(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, depthbufferTexture, 0);
    glDrawBuffer(GL_NONE); // No color buffer is drawn to.
    glActiveTexture(GL_TEXTURE0);

    GLenum depthbuffer_status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    if (depthbuffer_status != GL_FRAMEBUFFER_COMPLETE) {
        helios_runtime_error("ERROR (Visualizer::updateDepthBuffer): Depth-buffer framebuffer is incomplete (status " + std::to_string(depthbuffer_status) +
                             "). This typically occurs in environments with limited graphics support or missing GPU drivers.");
    }

    // Clear the screen
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    depthShader.useShader();

    updatePerspectiveTransformation();
    depthShader.setTransformationMatrix(perspectiveTransformationMatrix);

    depthShader.enableTextureMaps();
    depthShader.enableTextureMasks();

    render(true);

    assert(checkerrors());

    depth_buffer_data.resize(Wframebuffer * Hframebuffer);

    // Read back from the depth-buffer FBO that was just rendered into. Framebuffer objects
    // have no front/back buffer concept, so no glReadBuffer selection is needed here.
    glReadPixels(0, 0, Wframebuffer, Hframebuffer, GL_DEPTH_COMPONENT, GL_FLOAT, depth_buffer_data.data());
    glFinish();

    // Restore the default framebuffer so subsequent rendering is unaffected.
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    assert(checkerrors());

    // Updates this->depth_buffer_data()
}

void Visualizer::plotDepthMap() {
    if (message_flag) {
        std::cout << "Rendering depth map..." << std::flush;
    }

    updateDepthBuffer();

    // normalize data, flip in y direction, and invert the color space so white=closest, black = furthest
    float depth_min = (std::numeric_limits<float>::max)();
    float depth_max = (std::numeric_limits<float>::min)();
    for (auto depth: depth_buffer_data) {
        if (depth < depth_min) {
            depth_min = depth;
        }
        if (depth > depth_max) {
            depth_max = depth;
        }
    }
    std::vector<unsigned char> depth_uchar(depth_buffer_data.size() * 4);
    for (size_t i = 0; i < depth_buffer_data.size(); i++) {
        auto value = scast<unsigned char>(std::round((depth_buffer_data.at(i) - depth_min) / (depth_max - depth_min) * 255));
        value = clamp(value, scast<unsigned char>(0), scast<unsigned char>(255));
        size_t row = i / Wframebuffer;
        size_t col = i % Wframebuffer;
        size_t flipped_i = (Hframebuffer - 1 - row) * Wframebuffer + col; // flipping
        depth_uchar.at(flipped_i * 4) = 255 - value; // R
        depth_uchar.at(flipped_i * 4 + 1) = 255 - value; // G
        depth_uchar.at(flipped_i * 4 + 2) = 255 - value; // B
        depth_uchar.at(flipped_i * 4 + 3) = 255; // A
    }

    displayImage(depth_uchar, Wframebuffer, Hframebuffer);

    if (message_flag) {
        std::cout << "done." << std::endl;
    }
}

//! Pack a pixel window given as unsigned integers into the (x, y, width, height) form taken by Visualizer::renderAnnotationBuffers()
/**
 * Raises an error for a window too large to be a pixel window at all; whether it lies within the framebuffer is checked once the frame is rendered.
 */
static helios::int4 makePixelWindow(uint x0, uint y0, uint width, uint height, const char *caller) {
    constexpr uint max_coordinate = uint(std::numeric_limits<int>::max());
    if (x0 > max_coordinate || y0 > max_coordinate || width > max_coordinate || height > max_coordinate) {
        helios_runtime_error("ERROR (" + std::string(caller) + "): The pixel window starting at column " + std::to_string(x0) + ", row " + std::to_string(y0) + " with size " + std::to_string(width) + " x " +
                             std::to_string(height) + " is far larger than any framebuffer. Give a non-empty window inside the image; the framebuffer size is reported by getFramebufferSize().");
    }
    return helios::make_int4(int(x0), int(y0), int(width), int(height));
}

void Visualizer::renderAnnotationBuffers(std::vector<uint> &pixel_UUIDs, std::vector<float> &pixel_depth, uint &width_pixels, uint &height_pixels, const helios::int4 *pixel_window, const char *caller) {
    makeContextCurrent("Visualizer::renderAnnotationBuffers");

    // Pick up any change made to the Context since the last render, so that the annotations never describe primitives that have since moved or been deleted.
    buildContextGeometry_private();

    // Upload the geometry and settle what is decided at render time, such as the default camera that is fitted to the scene, so that the annotations describe the same view as the image whichever of the
    // two is produced first. The colour frame itself is not rendered: the annotation pass does not draw from it, and rendering it made every annotation call cost two renders.
    prepareFrameGeometry();

    // The rectangle read back, in pixels: its left column and top row in the image, and its size. The whole image unless a window was asked for.
    uint window_x0 = 0, window_y0 = 0, window_width = Wframebuffer, window_height = Hframebuffer;
    if (pixel_window != nullptr) {
        // x, y: left column and top row; z, w: width and height
        if (pixel_window->x < 0 || pixel_window->y < 0 || pixel_window->z <= 0 || pixel_window->w <= 0 || size_t(pixel_window->x) + size_t(pixel_window->z) > Wframebuffer ||
            size_t(pixel_window->y) + size_t(pixel_window->w) > Hframebuffer) {
            helios_runtime_error("ERROR (" + std::string(caller) + "): The pixel window starting at column " + std::to_string(pixel_window->x) + ", row " + std::to_string(pixel_window->y) + " with size " +
                                 std::to_string(pixel_window->z) + " x " + std::to_string(pixel_window->w) + " does not lie within the " + std::to_string(Wframebuffer) + " x " + std::to_string(Hframebuffer) +
                                 " framebuffer. Give a non-empty window inside the image; the framebuffer size is reported by getFramebufferSize().");
        }
        window_x0 = uint(pixel_window->x);
        window_y0 = uint(pixel_window->y);
        window_width = uint(pixel_window->z);
        window_height = uint(pixel_window->w);
    }
    // OpenGL counts rows from the bottom of the image
    const uint window_gl_row0 = Hframebuffer - window_y0 - window_height;

    width_pixels = window_width;
    height_pixels = window_height;
    const size_t pixel_count = size_t(window_width) * size_t(window_height);

    GLint previous_framebuffer = 0;
    glGetIntegerv(GL_FRAMEBUFFER_BINDING, &previous_framebuffer);
    GLint previous_viewport[4];
    glGetIntegerv(GL_VIEWPORT, previous_viewport);

    if (annotationFramebufferID == 0) {
        glGenFramebuffers(1, &annotationFramebufferID);
        glGenTextures(1, &annotationIndexTexture);
        glGenTextures(1, &annotationDepthTexture);
        glGenRenderbuffers(1, &annotationDepthRenderbuffer);
    }

    glBindFramebuffer(GL_FRAMEBUFFER, annotationFramebufferID);

    // (Re)allocate the attachments whenever the framebuffer size has changed, e.g. after a window resize
    if (annotation_buffer_width != Wframebuffer || annotation_buffer_height != Hframebuffer) {
        glActiveTexture(GL_TEXTURE0);

        glBindTexture(GL_TEXTURE_2D, annotationIndexTexture);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RG32I, Wframebuffer, Hframebuffer, 0, GL_RG_INTEGER, GL_INT, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, annotationIndexTexture, 0);

        glBindTexture(GL_TEXTURE_2D, annotationDepthTexture);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_R32F, Wframebuffer, Hframebuffer, 0, GL_RED, GL_FLOAT, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, annotationDepthTexture, 0);

        glBindTexture(GL_TEXTURE_2D, 0);

        glBindRenderbuffer(GL_RENDERBUFFER, annotationDepthRenderbuffer);
        glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT32F, Wframebuffer, Hframebuffer);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, annotationDepthRenderbuffer);
        glBindRenderbuffer(GL_RENDERBUFFER, 0);

        annotation_buffer_width = Wframebuffer;
        annotation_buffer_height = Hframebuffer;
    }

    const GLenum draw_buffers[2] = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1};
    glDrawBuffers(2, draw_buffers);

    const GLenum annotation_framebuffer_status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    if (annotation_framebuffer_status != GL_FRAMEBUFFER_COMPLETE) {
        glBindFramebuffer(GL_FRAMEBUFFER, previous_framebuffer);
        helios_runtime_error("ERROR (Visualizer::renderAnnotationBuffers): Annotation framebuffer is incomplete (status " + std::to_string(annotation_framebuffer_status) +
                             "). The graphics driver does not support rendering to the integer and floating-point targets that bounding boxes, segmentation masks and depth images are computed from.");
    }

    glViewport(0, 0, Wframebuffer, Hframebuffer);

    // The projection is that of the whole image, so a window's pixels are exactly those of the whole-image maps; the scissor confines the
    // clear and the fragments drawn to the window. The clear below respects it too.
    if (pixel_window != nullptr) {
        glEnable(GL_SCISSOR_TEST);
        glScissor(GLint(window_x0), GLint(window_gl_row0), GLsizei(window_width), GLsizei(window_height));
    }

    // Pixels that no primitive covers keep these values: no primitive, and a depth of -1
    const GLint no_primitive[4] = {0, 0, 0, 0};
    const GLfloat no_depth[4] = {-1.f, 0.f, 0.f, 0.f};
    glClearBufferiv(GL_COLOR, 0, no_primitive);
    glClearBufferfv(GL_COLOR, 1, no_depth);
    glClear(GL_DEPTH_BUFFER_BIT);

    annotationShader.useShader();

    updatePerspectiveTransformation();
    annotationShader.setTransformationMatrix(perspectiveTransformationMatrix);

    annotationShader.enableTextureMaps();
    annotationShader.enableTextureMasks();

    // The values written by this pass are data, not colors, so they must replace what is in the buffer rather than be blended with it.
    glDisable(GL_BLEND);

    render(true);

    glFinish();

    std::vector<GLint> primitive_index_data(2 * pixel_count);
    std::vector<GLfloat> depth_data(pixel_count);

    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadBuffer(GL_COLOR_ATTACHMENT0);
    glReadPixels(GLint(window_x0), GLint(window_gl_row0), GLsizei(window_width), GLsizei(window_height), GL_RG_INTEGER, GL_INT, primitive_index_data.data());
    glReadBuffer(GL_COLOR_ATTACHMENT1);
    glReadPixels(GLint(window_x0), GLint(window_gl_row0), GLsizei(window_width), GLsizei(window_height), GL_RED, GL_FLOAT, depth_data.data());
    const GLenum read_error = glGetError();

    // Restore the state that the rest of the Visualizer relies on
    glDisable(GL_SCISSOR_TEST);
    glEnable(GL_BLEND);
    glBindFramebuffer(GL_FRAMEBUFFER, previous_framebuffer);
    glViewport(previous_viewport[0], previous_viewport[1], previous_viewport[2], previous_viewport[3]);

    if (read_error != GL_NO_ERROR) {
        helios_runtime_error("ERROR (Visualizer::renderAnnotationBuffers): Reading back the annotation framebuffer failed (OpenGL error " + std::to_string(read_error) + ").");
    }

    // Translate (geometry type, face index) into Context primitive UUIDs. Only rectangles and triangles are drawn by this pass.
    // Building the lookup visits every displayed primitive, and it depends only on which primitive occupies which face slot,
    // so it is kept until a primitive is added or deleted or the buffers are compacted - not rebuilt for a move or recolor.
    if (!annotation_face_lookup_built || annotation_face_lookup_revision != geometry_handler.getLayoutRevision()) {
        annotation_face_lookup.assign(GeometryHandler::all_geometry_types.size(), {});
        for (size_t type_index = 0; type_index < GeometryHandler::all_geometry_types.size(); type_index++) {
            const GeometryHandler::VisualizerGeometryType geometry_type = GeometryHandler::all_geometry_types.at(type_index);
            if (geometry_type == GeometryHandler::GEOMETRY_TYPE_RECTANGLE || geometry_type == GeometryHandler::GEOMETRY_TYPE_TRIANGLE) {
                annotation_face_lookup.at(type_index) = geometry_handler.getFaceContextUUIDs(geometry_type);
            }
        }
        annotation_face_lookup_revision = geometry_handler.getLayoutRevision();
        annotation_face_lookup_built = true;
        annotation_face_lookup_build_count++;
    }
    const std::vector<std::vector<uint>> &face_context_UUIDs = annotation_face_lookup;

    pixel_UUIDs.assign(pixel_count, 0);
    pixel_depth.assign(pixel_count, -1.f);

    // OpenGL returns rows bottom-up; the buffers handed back are top-down, which is the orientation of a saved image and of every annotation format.
    for (uint j = 0; j < window_height; j++) {
        const size_t source_row = size_t(window_height - 1 - j) * size_t(window_width);
        const size_t output_row = size_t(j) * size_t(window_width);
        for (uint i = 0; i < window_width; i++) {
            const GLint geometry_type_plus_one = primitive_index_data[2 * (source_row + i)];
            if (geometry_type_plus_one == 0) { // nothing visible in this pixel
                continue;
            }
            pixel_depth[output_row + i] = depth_data[source_row + i];

            const std::vector<uint> &type_face_UUIDs = face_context_UUIDs.at(size_t(geometry_type_plus_one - 1));
            const GLint face_index = primitive_index_data[2 * (source_row + i) + 1];
            if (face_index >= 0 && size_t(face_index) < type_face_UUIDs.size()) {
                // Zero for geometry that is not a Context primitive: it hides what is behind it, but is not itself an annotatable object
                pixel_UUIDs[output_row + i] = type_face_UUIDs[size_t(face_index)];
            }
        }
    }
}

helios::Context *Visualizer::getContextForAnnotation(const std::string &caller) const {
    if (context == nullptr) {
        helios_runtime_error("ERROR (" + caller + "): No Context geometry has been given to the Visualizer. Call buildContextGeometry() before requesting annotations, which describe the primitives of the Context.");
    }
    return context;
}

void Visualizer::getPixelUUIDs(std::vector<uint> &pixel_UUIDs, uint &width_pixels, uint &height_pixels) {
    static_cast<void>(getContextForAnnotation("Visualizer::getPixelUUIDs"));
    std::vector<float> pixel_depth;
    renderAnnotationBuffers(pixel_UUIDs, pixel_depth, width_pixels, height_pixels);
}

void Visualizer::getDepthImage(std::vector<float> &depth_pixels, uint &width_pixels, uint &height_pixels) {
    std::vector<uint> pixel_UUIDs;
    renderAnnotationBuffers(pixel_UUIDs, depth_pixels, width_pixels, height_pixels);
}

void Visualizer::getPixelUUIDs(std::vector<uint> &pixel_UUIDs, uint x0, uint y0, uint width, uint height) {
    static_cast<void>(getContextForAnnotation("Visualizer::getPixelUUIDs"));
    std::vector<float> pixel_depth;
    const helios::int4 pixel_window = makePixelWindow(x0, y0, width, height, "Visualizer::getPixelUUIDs");
    uint width_returned, height_returned;
    renderAnnotationBuffers(pixel_UUIDs, pixel_depth, width_returned, height_returned, &pixel_window, "Visualizer::getPixelUUIDs");
}

void Visualizer::getDepthImage(std::vector<float> &depth_pixels, uint x0, uint y0, uint width, uint height) {
    std::vector<uint> pixel_UUIDs;
    const helios::int4 pixel_window = makePixelWindow(x0, y0, width, height, "Visualizer::getDepthImage");
    uint width_returned, height_returned;
    renderAnnotationBuffers(pixel_UUIDs, depth_pixels, width_returned, height_returned, &pixel_window, "Visualizer::getDepthImage");
}

void Visualizer::getPixelUUIDsAndDepth(std::vector<uint> &pixel_UUIDs, std::vector<float> &depth_pixels, uint &width_pixels, uint &height_pixels) {
    static_cast<void>(getContextForAnnotation("Visualizer::getPixelUUIDsAndDepth"));
    renderAnnotationBuffers(pixel_UUIDs, depth_pixels, width_pixels, height_pixels, nullptr, "Visualizer::getPixelUUIDsAndDepth");
}

void Visualizer::getPixelUUIDsAndDepth(std::vector<uint> &pixel_UUIDs, std::vector<float> &depth_pixels, uint x0, uint y0, uint width, uint height) {
    static_cast<void>(getContextForAnnotation("Visualizer::getPixelUUIDsAndDepth"));
    const helios::int4 pixel_window = makePixelWindow(x0, y0, width, height, "Visualizer::getPixelUUIDsAndDepth");
    uint width_returned, height_returned;
    renderAnnotationBuffers(pixel_UUIDs, depth_pixels, width_returned, height_returned, &pixel_window, "Visualizer::getPixelUUIDsAndDepth");
}

void Visualizer::preparePathTracerView(PathTracerCamera &camera, std::vector<PathTracerPrimitive> &primitives, size_t &skipped_geometry_count) {
    makeContextCurrent("Visualizer::preparePathTracerView");

    // As for the annotation pass: pick up Context changes and settle the default camera, so that the description matches a saved image
    buildContextGeometry_private();
    prepareFrameGeometry();

    camera.position = camera_eye_location;
    camera.lookat = camera_lookat_center;
    const glm::vec3 up = cameraUpVector();
    camera.up = make_vec3(up.x, up.y, up.z);
    camera.vertical_fov_degrees = camera_FOV;
    camera.resolution = make_uint2(Wframebuffer, Hframebuffer);
    camera.principal_point_set = camera_principal_point_set;
    camera.principal_point = make_vec2(camera_principal_column, camera_principal_row);

    primitives.clear();
    skipped_geometry_count = 0;
    std::unordered_map<uint, PathTracerMaterial> material_of_ID;
    for (const size_t geometry_ID: geometry_handler.getAllGeometryIDs()) {
        if (geometry_handler.getDeleteFlag(geometry_ID) || !geometry_handler.isPrimitiveVisible(geometry_ID) || geometry_handler.isSkyGeometry(geometry_ID)) {
            continue;
        }
        const auto &index_map = geometry_handler.getIndexMap(geometry_ID);
        if (geometry_handler.getCoordinateFlagData_ptr(index_map.geometry_type)->at(index_map.coordinate_flag_index) == COORDINATES_WINDOW_NORMALIZED) {
            continue; // an overlay (colorbar, watermark, text, navigation gizmo), not part of the scene
        }
        if (!geometry_handler.isContextGeometry(geometry_ID)) {
            skipped_geometry_count++;
            continue;
        }
        if (GeometryHandler::getContextFaceNumber(geometry_ID) != 0) {
            continue; // a further face of a voxel, which is listed once through its first face
        }
        PathTracerPrimitive primitive;
        primitive.UUID = GeometryHandler::getContextUUID(geometry_ID);
        primitive.color = geometry_handler.getColor(geometry_ID);
        // Texture flag 1: the texture gives the color; 2: the color is used and the texture's alpha cuts out the shape; 0: plain color.
        // GeometryHandler::useTextureColor() sets flag 1 without checking for a texture, so a color texture is required as well.
        primitive.use_texture_color = geometry_handler.getTextureFlagData_ptr(index_map.geometry_type)->at(index_map.texture_flag_index) == 1 && !context->getPrimitiveColorTextureFile(primitive.UUID).empty();
        // Read once per material (its labels are looked up by name); PathTracer::setScene() checks each primitive against its material
        const uint material_ID = context->getPrimitiveMaterialID(primitive.UUID);
        auto material = material_of_ID.find(material_ID);
        if (material == material_of_ID.end()) {
            material = material_of_ID.emplace(material_ID, pathTracerMaterialFromContext(context, primitive.UUID)).first;
        }
        primitive.material = material->second;
        primitive.use_normal_map = normal_maps_enabled; // as the OpenGL view (enableNormalMaps(), disableNormalMaps())
        primitive.use_smooth_normals = smooth_shading_enabled; // as the OpenGL view (enableSmoothShading(), disableSmoothShading())
        primitives.push_back(primitive);
    }

    if (skipped_geometry_count > 0 && message_flag) {
        std::cerr << "WARNING (Visualizer path tracer): " << skipped_geometry_count
                  << " visible geometry element(s) were added directly to the Visualizer rather than to the Context (rectangles, triangles, points or lines in 3D). They are not path traced and do not appear in the rendered image." << std::endl;
    }
}

std::vector<RGBAcolor> Visualizer::renderOverlayLayer() {
    makeContextCurrent("Visualizer::renderOverlayLayer");

    // What is hidden and changed for this pass is put back however it ends, so that an error does not leave the Visualizer without its scene. Overlays are
    // not lit, so they are drawn without a lighting model: the light sources, of which a render takes any number, then have no part in it.
    struct Restore {
        Visualizer &visualizer;
        LightingModel lighting_model;
        std::vector<size_t> hidden;
        void operator()() {
            visualizer.primaryLightingModel = lighting_model;
            for (const size_t geometry_ID: hidden) {
                visualizer.geometry_handler.setVisibility(geometry_ID, true);
            }
            hidden.clear();
        }
        ~Restore() {
            (*this)();
        }
    } restore{*this, primaryLightingModel, {}};
    primaryLightingModel = LIGHTING_NONE;

    // Hide everything but the overlays: the 3D scene, the sky, the background rectangle and the navigation gizmo (which printWindow() leaves out too)
    const std::set<size_t> gizmo(navigation_gizmo_IDs.begin(), navigation_gizmo_IDs.end());
    size_t overlay_count = 0;
    for (const size_t geometry_ID: geometry_handler.getAllGeometryIDs()) {
        if (geometry_handler.getDeleteFlag(geometry_ID) || !geometry_handler.isPrimitiveVisible(geometry_ID)) {
            continue;
        }
        const auto &index_map = geometry_handler.getIndexMap(geometry_ID);
        const bool window_normalized = geometry_handler.getCoordinateFlagData_ptr(index_map.geometry_type)->at(index_map.coordinate_flag_index) == COORDINATES_WINDOW_NORMALIZED;
        const bool background = geometry_ID == background_rectangle_ID || geometry_handler.isSkyGeometry(geometry_ID) || gizmo.count(geometry_ID) > 0;
        if (window_normalized && !background) {
            overlay_count++;
            continue;
        }
        geometry_handler.setVisibility(geometry_ID, false);
        restore.hidden.push_back(geometry_ID);
    }

    std::vector<RGBAcolor> pixels;
    if (overlay_count > 0) {
        // Over a transparent background, color blends as usual but alpha accumulates as "over" does (1 - (1 - a1)(1 - a2)...), so the
        // layer comes out with its color premultiplied by a correct alpha
        glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
        renderOnTransparentBackground();
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        glFinish();
        if (headless && offscreenFramebufferID != 0) {
            pixels = readOffscreenPixelsRGBA(true);
        } else {
            std::vector<unsigned char> data(size_t(Wframebuffer) * Hframebuffer * 4);
            glPixelStorei(GL_PACK_ALIGNMENT, 1);
            glReadBuffer(GL_BACK);
            glReadPixels(0, 0, GLsizei(Wframebuffer), GLsizei(Hframebuffer), GL_RGBA, GL_UNSIGNED_BYTE, data.data());
            pixels.reserve(size_t(Wframebuffer) * Hframebuffer);
            for (int row = int(Hframebuffer) - 1; row >= 0; row--) { // OpenGL rows run from the bottom
                for (size_t column = 0; column < Wframebuffer; column++) {
                    const size_t byte = (size_t(row) * Wframebuffer + column) * 4;
                    pixels.push_back(make_RGBAcolor(data[byte] / 255.f, data[byte + 1] / 255.f, data[byte + 2] / 255.f, data[byte + 3] / 255.f));
                }
            }
        }
    }

    restore();
    transferBufferData();
    rendered_frame_is_current = false; // the frame buffer now holds the overlays alone
    return pixels;
}

void Visualizer::setPathTraceSkyUniform(const RGBcolor &color, float strength) {
    if (!(strength >= 0.f) || !std::isfinite(strength)) {
        helios_runtime_error("ERROR (Visualizer::setPathTraceSkyUniform): The sky strength is " + std::to_string(strength) + "; it must be finite and not negative.");
    }
    path_trace_sky_radiance = strength * make_vec3(srgbToLinear(color.r), srgbToLinear(color.g), srgbToLinear(color.b));
    path_trace_sky_is_nishita = false;
}

namespace {
    //! Parameters of the sky model for the Visualizer's settings and light direction
    NishitaSkyParameters nishitaParameters(const Visualizer::PathTraceNishitaSky &sky, const vec3 &sun_direction) {
        NishitaSkyParameters parameters;
        parameters.sun_direction = sun_direction;
        parameters.strength = sky.strength;
        parameters.sun_intensity = sky.sun_intensity;
        parameters.sun_disc = sky.sun_disc;
        parameters.sun_angular_diameter_degrees = sky.sun_angular_diameter_degrees;
        parameters.altitude = sky.altitude;
        parameters.air_density = sky.air_density;
        parameters.dust_density = sky.dust_density;
        parameters.ozone_density = sky.ozone_density;
        parameters.ground_albedo = make_vec3(srgbToLinear(sky.ground_color.r), srgbToLinear(sky.ground_color.g), srgbToLinear(sky.ground_color.b));
        return parameters;
    }
} // namespace

void Visualizer::setPathTraceSkyNishita(const PathTraceNishitaSky &sky) {
    // The light direction is checked when rendering, since it may still change
    validateNishitaSkyParameters(nishitaParameters(sky, make_vec3(0, 0, 1)), "Visualizer::setPathTraceSkyNishita");
    path_trace_nishita_sky = sky;
    path_trace_sky_is_nishita = true;
}

void Visualizer::setPathTraceSkyNishita() {
    setPathTraceSkyNishita(PathTraceNishitaSky());
}

void Visualizer::setPathTraceSun(const RGBcolor &color, float irradiance, float angular_diameter_degrees) {
    if (!(irradiance >= 0.f) || !std::isfinite(irradiance)) {
        helios_runtime_error("ERROR (Visualizer::setPathTraceSun): The sun irradiance is " + std::to_string(irradiance) + "; it must be finite and not negative.");
    }
    if (!(angular_diameter_degrees > 0.f && angular_diameter_degrees < 180.f)) {
        helios_runtime_error("ERROR (Visualizer::setPathTraceSun): The sun's angular diameter is " + std::to_string(angular_diameter_degrees) + " degrees; it must lie strictly between 0 and 180.");
    }
    path_trace_sun_enabled = true;
    path_trace_sun_irradiance = irradiance * make_vec3(srgbToLinear(color.r), srgbToLinear(color.g), srgbToLinear(color.b));
    path_trace_sun_angular_diameter = angular_diameter_degrees;
}

void Visualizer::disablePathTraceSun() {
    path_trace_sun_enabled = false;
}

std::string Visualizer::getLastPathTraceDevice() const {
    return path_tracer_cache == nullptr ? std::string() : path_tracer_cache->last_device;
}

void Visualizer::renderPathTraced(const std::string &output_file, const PathTraceSettings &settings) {
    if (output_file.empty()) {
        helios_runtime_error("ERROR (Visualizer::renderPathTraced): The output file name is empty.");
    }
    std::string extension = getFileExtension(output_file);
    std::transform(extension.begin(), extension.end(), extension.begin(), [](unsigned char character) { return static_cast<char>(std::tolower(character)); });
    if (extension != ".png" && extension != ".jpg" && extension != ".jpeg" && extension != ".exr") {
        helios_runtime_error("ERROR (Visualizer::renderPathTraced): The output file '" + output_file + "' must end in .png, .jpg, .jpeg or .exr, which sets the image format.");
    }
    if (!std::isfinite(settings.exposure_stops)) {
        helios_runtime_error("ERROR (Visualizer::renderPathTraced): The exposure must be finite.");
    }
    if (settings.pixel_filter == PathTracePixelFilter::BLACKMAN_HARRIS && (!(settings.filter_width > 0.f) || !std::isfinite(settings.filter_width))) {
        helios_runtime_error("ERROR (Visualizer::renderPathTraced): The filter width is " + std::to_string(settings.filter_width) + " pixels; it must be positive and finite.");
    }
    if (!(settings.aperture_diameter >= 0.f) || !std::isfinite(settings.aperture_diameter)) {
        helios_runtime_error("ERROR (Visualizer::renderPathTraced): The aperture diameter is " + std::to_string(settings.aperture_diameter) + "; it must be finite and not negative.");
    }
    if (!(settings.focus_distance >= 0.f) || !std::isfinite(settings.focus_distance)) {
        helios_runtime_error("ERROR (Visualizer::renderPathTraced): The focus distance is " + std::to_string(settings.focus_distance) + "; it must be finite and not negative (0 focuses on the look-at point).");
    }
    if (settings.write_aovs && extension != ".exr") {
        helios_runtime_error("ERROR (Visualizer::renderPathTraced): write_aovs adds channels to an EXR image, but the output file '" + output_file + "' is not an .exr file.");
    }
    if (context == nullptr) {
        helios_runtime_error("ERROR (Visualizer::renderPathTraced): No Context geometry has been given to the Visualizer. Call buildContextGeometry() first.");
    }
    if (path_trace_sky_is_nishita && path_trace_sun_enabled) {
        helios_runtime_error(
                "ERROR (Visualizer::renderPathTraced): Both a physical sky (setPathTraceSkyNishita), which includes the sun, and a separate sun (setPathTraceSun) are set, which would light the scene with two suns. Call disablePathTraceSun(), "
                "or use setPathTraceSkyUniform() with the separate sun.");
    }

    PathTracerCamera camera;
    std::vector<PathTracerPrimitive> primitives;
    size_t skipped_geometry_count = 0;
    preparePathTracerView(camera, primitives, skipped_geometry_count);
    camera.aperture_diameter = settings.aperture_diameter;
    if (settings.focus_distance > 0.f) {
        camera.focus_distance = settings.focus_distance;
    } else {
        // The look-at point lies on the optical axis, so its distance is its depth along the view
        camera.focus_distance = (camera.lookat - camera.position).magnitude();
    }

    if (path_tracer_cache == nullptr) {
        path_tracer_cache = std::make_unique<PathTracerCache>();
    }
    PathTracerLighting lighting;
    lighting.sun_direction = light_direction;
    if (path_trace_sky_is_nishita) {
        // The sky is computed again only when its settings or the light direction changed
        const NishitaSkyParameters sky_parameters = nishitaParameters(path_trace_nishita_sky, light_direction);
        if (!path_tracer_cache->sky_valid || !sameNishitaSkyParameters(sky_parameters, path_tracer_cache->sky_parameters)) {
            path_tracer_cache->sky_valid = false;
            path_tracer_cache->sky = computeNishitaSky(sky_parameters);
            path_tracer_cache->sky_parameters = sky_parameters;
            path_tracer_cache->sky_valid = true;
        }
        const NishitaSky &sky = path_tracer_cache->sky;
        lighting.sky_map = sky.map;
        lighting.sun_enabled = sky.sun_irradiance.x > 0.f || sky.sun_irradiance.y > 0.f || sky.sun_irradiance.z > 0.f;
        lighting.sun_irradiance = sky.sun_irradiance;
        lighting.sun_angular_diameter_degrees = path_trace_nishita_sky.sun_angular_diameter_degrees;
        lighting.sun_visible_to_camera = true;
        lighting.fade_below_horizon_for_camera = path_trace_nishita_sky.fade_ground_in_view;
    } else {
        lighting.sky_radiance = path_trace_sky_radiance;
        lighting.sun_enabled = path_trace_sun_enabled;
        lighting.sun_irradiance = path_trace_sun_irradiance;
        lighting.sun_angular_diameter_degrees = path_trace_sun_angular_diameter;
    }
    for (const auto &[light_ID, light_source]: light_sources) {
        if (!light_source.enabled) {
            continue;
        }
        PathTracerLightSource source;
        source.shape = static_cast<PathTracerLightSource::Shape>(light_source.type); // the same values
        source.position = light_source.position;
        if (light_source.type != LIGHT_SOURCE_SPHERE) {
            source.axis_x = rotateAboutXYZ(make_vec3(1, 0, 0), light_source.rotation);
            source.axis_y = rotateAboutXYZ(make_vec3(0, 1, 0), light_source.rotation);
        }
        source.half_x = (light_source.type == LIGHT_SOURCE_RECTANGLE) ? 0.5f * light_source.size.x : light_source.radius;
        source.half_y = (light_source.type == LIGHT_SOURCE_RECTANGLE) ? 0.5f * light_source.size.y : light_source.radius;
        // The intensity is what a surface receives that sees nothing but the source
        source.exitance = light_source.intensity * make_vec3(srgbToLinear(light_source.color.r), srgbToLinear(light_source.color.g), srgbToLinear(light_source.color.b));
        lighting.light_sources.push_back(source);
    }
    PathTracerRenderSettings render_settings;
    render_settings.samples_per_pixel = settings.samples_per_pixel;
    render_settings.max_bounces = settings.max_bounces;
    render_settings.seed = settings.seed;
    render_settings.pixel_filter = (settings.pixel_filter == PathTracePixelFilter::BOX) ? PathTracerPixelFilterType::BOX : PathTracerPixelFilterType::BLACKMAN_HARRIS;
    render_settings.filter_width = settings.filter_width;

    // The backend and the scene builder are kept between renders, so that the acceleration structure is rebuilt only when the scene's
    // geometry changed; a new device or Context gets a new backend
    const PathTracerDevice device = (settings.device == PathTraceDevice::CPU) ? PathTracerDevice::CPU : (settings.device == PathTraceDevice::VULKAN ? PathTracerDevice::VULKAN : PathTracerDevice::AUTO);
    if (path_tracer_cache->tracer_context != context) {
        path_tracer_cache->backend.reset();
        path_tracer_cache->scene_builder = std::make_unique<PathTracerSceneBuilder>(context);
        path_tracer_cache->tracer_context = context;
    }
    const PathTracerTraversal traversal = settings.hardware_ray_tracing ? PathTracerTraversal::AUTO : PathTracerTraversal::SOFTWARE;
    if (path_tracer_cache->backend == nullptr || path_tracer_cache->backend_device != device || path_tracer_cache->backend_traversal != traversal) {
        path_tracer_cache->backend = PathTracerBackend::create(context, device, traversal);
        path_tracer_cache->backend_device = device;
        path_tracer_cache->backend_traversal = traversal;
        if (message_flag && device == PathTracerDevice::AUTO && path_tracer_cache->backend->name() == "cpu") {
            std::cout << "No usable GPU was found for path tracing, so it runs on the CPU (" << pathtracer_gpu::probeVulkan().reason << ")" << std::endl;
        }
    }
    if (message_flag) {
        std::cout << "Path tracing " << camera.resolution.x << " x " << camera.resolution.y << " pixels with " << settings.samples_per_pixel << " samples per pixel on the "
                  << (path_tracer_cache->backend->name() == "cpu" ? "CPU" : (path_tracer_cache->backend->name() == "vulkan" ? "GPU (Vulkan)" : "GPU (Vulkan, hardware ray tracing)")) << "..." << std::flush;
    }
    Timer timer;
    timer.tic();
    PathTracerBackend &tracer = *path_tracer_cache->backend;
    const std::shared_ptr<const PathTracerSceneData> scene_data = std::make_shared<const PathTracerSceneData>(path_tracer_cache->scene_builder->build(primitives));
    if (scene_data->unusable_vertex_normal_count > 0) {
        std::cerr << "WARNING (Visualizer::renderPathTraced): " << scene_data->unusable_vertex_normal_count << " vertex normal(s) of smooth-shaded triangles, the first of primitive " << scene_data->first_unusable_vertex_normal_UUID
                  << ", are zero or not finite. Those vertices are shaded with the normal of their triangle instead." << std::endl;
    }
    tracer.setSceneData(scene_data);
    path_tracer_cache->last_device = tracer.name();
    std::vector<vec3> radiance;
    if (settings.denoise) {
        PathTracerFeatures features;
        tracer.renderRadiance(camera, lighting, render_settings, radiance, &features);
        denoisePathTracerFeatures(camera.resolution.x, camera.resolution.y, features, PathTracerDenoiseSettings());
        radiance = features.radiance();
    } else {
        tracer.renderRadiance(camera, lighting, render_settings, radiance);
    }

    const uint width = camera.resolution.x;
    const uint height = camera.resolution.y;
    if (extension == ".exr") {
        std::vector<std::vector<float>> channels(3, std::vector<float>(radiance.size()));
        std::vector<std::string> names = {"R", "G", "B"};
        for (size_t pixel = 0; pixel < radiance.size(); pixel++) {
            channels[0][pixel] = radiance[pixel].x;
            channels[1][pixel] = radiance[pixel].y;
            channels[2][pixel] = radiance[pixel].z;
        }
        if (settings.write_aovs) {
            // Of the surface seen through each pixel's centre (with a pinhole, so that they are sharp whatever the aperture)
            PathTracerCamera pinhole = camera;
            pinhole.aperture_diameter = 0.f;
            PathTracerFirstHit first_hit;
            tracer.renderFirstHit(pinhole, first_hit);
            const size_t count = radiance.size();
            std::vector<float> albedo_r(count), albedo_g(count), albedo_b(count), normal_x(count), normal_y(count), normal_z(count), primitive(count);
            for (size_t pixel = 0; pixel < count; pixel++) {
                albedo_r[pixel] = first_hit.albedo[pixel].r;
                albedo_g[pixel] = first_hit.albedo[pixel].g;
                albedo_b[pixel] = first_hit.albedo[pixel].b;
                normal_x[pixel] = first_hit.normal[pixel].x;
                normal_y[pixel] = first_hit.normal[pixel].y;
                normal_z[pixel] = first_hit.normal[pixel].z;
                primitive[pixel] = float(first_hit.pixel_UUIDs[pixel]); // exact for UUIDs below 2^24 - 1
            }
            for (auto &[name, values]: std::vector<std::pair<std::string, std::vector<float> *>>{
                         {"albedo.R", &albedo_r}, {"albedo.G", &albedo_g}, {"albedo.B", &albedo_b}, {"N.X", &normal_x}, {"N.Y", &normal_y}, {"N.Z", &normal_z}, {"Z", &first_hit.depth}, {"primitive", &primitive}}) {
                names.push_back(name);
                channels.push_back(std::move(*values));
            }
        }
        writeEXR(output_file, width, height, channels, names);
    } else {
        const PathTracerViewTransform transform = (settings.view_transform == PathTraceViewTransform::AGX) ? PathTracerViewTransform::AGX : PathTracerViewTransform::STANDARD;
        std::vector<RGBcolor> pixels(radiance.size());
        for (size_t pixel = 0; pixel < radiance.size(); pixel++) {
            const vec3 display = pathTracerDisplayColor(radiance[pixel], transform, settings.exposure_stops);
            pixels[pixel] = make_RGBcolor(display.x, display.y, display.z);
        }
        if (settings.draw_overlays) {
            // The overlays come premultiplied by their alpha, and are laid over the displayed image as the window lays them over the scene
            const std::vector<RGBAcolor> overlay = renderOverlayLayer();
            if (!overlay.empty()) {
                if (overlay.size() != pixels.size()) {
                    helios_runtime_error("ERROR (Visualizer::renderPathTraced): The overlay layer has " + std::to_string(overlay.size()) + " pixels but the image has " + std::to_string(pixels.size()) + ". This is a bug in the Visualizer.");
                }
                for (size_t pixel = 0; pixel < pixels.size(); pixel++) {
                    const float transparency = 1.f - overlay[pixel].a;
                    pixels[pixel] = make_RGBcolor(overlay[pixel].r + transparency * pixels[pixel].r, overlay[pixel].g + transparency * pixels[pixel].g, overlay[pixel].b + transparency * pixels[pixel].b);
                }
            }
        }
        if (extension == ".png") {
            std::vector<RGBAcolor> rgba(pixels.size());
            for (size_t pixel = 0; pixel < pixels.size(); pixel++) {
                rgba[pixel] = make_RGBAcolor(pixels[pixel], 1.f);
            }
            writePNG(output_file, width, height, rgba);
        } else {
            // writeJPEG() takes its rows bottom-up, whereas the image here has row 0 at the top
            std::vector<RGBcolor> bottom_up(pixels.size());
            for (uint row = 0; row < height; row++) {
                std::copy(pixels.begin() + size_t(row) * width, pixels.begin() + size_t(row + 1) * width, bottom_up.begin() + size_t(height - 1 - row) * width);
            }
            writeJPEG(output_file, width, height, bottom_up);
        }
    }
    if (message_flag) {
        std::cout << "done (" << timer.toc("mute") << " s). Wrote " << output_file << std::endl;
    }
}

void Visualizer::writeImageBoundingBoxes(const std::string &primitive_data_label, uint object_class_ID, const std::string &image_file, const std::string &classes_txt_file, const std::string &image_path) {
    writeImageBoundingBoxes(std::vector<std::string>{primitive_data_label}, std::vector<uint>{object_class_ID}, image_file, classes_txt_file, image_path);
}

void Visualizer::writeImageBoundingBoxes(const std::vector<std::string> &primitive_data_label, const std::vector<uint> &object_class_ID, const std::string &image_file, const std::string &classes_txt_file, const std::string &image_path) {
    const helios::Context *annotated_context = getContextForAnnotation("Visualizer::writeImageBoundingBoxes");
    if (primitive_data_label.size() != object_class_ID.size()) {
        helios_runtime_error("ERROR (Visualizer::writeImageBoundingBoxes): The lengths of primitive_data_label and object_class_ID vectors must be the same.");
    }

    std::vector<uint> pixel_UUIDs;
    std::vector<float> pixel_depth;
    uint width_pixels, height_pixels;
    renderAnnotationBuffers(pixel_UUIDs, pixel_depth, width_pixels, height_pixels);

    helios::annotation::writeLabelBoundingBoxes(annotated_context, pixel_UUIDs, make_int2(int(width_pixels), int(height_pixels)), primitive_data_label, object_class_ID, image_file, classes_txt_file, image_path, false,
                                                "Visualizer::writeImageBoundingBoxes");
}

void Visualizer::writeImageBoundingBoxes_ObjectData(const std::string &object_data_label, uint object_class_ID, const std::string &image_file, const std::string &classes_txt_file, const std::string &image_path) {
    writeImageBoundingBoxes_ObjectData(std::vector<std::string>{object_data_label}, std::vector<uint>{object_class_ID}, image_file, classes_txt_file, image_path);
}

void Visualizer::writeImageBoundingBoxes_ObjectData(const std::vector<std::string> &object_data_label, const std::vector<uint> &object_class_ID, const std::string &image_file, const std::string &classes_txt_file, const std::string &image_path) {
    const helios::Context *annotated_context = getContextForAnnotation("Visualizer::writeImageBoundingBoxes_ObjectData");
    if (object_data_label.size() != object_class_ID.size()) {
        helios_runtime_error("ERROR (Visualizer::writeImageBoundingBoxes_ObjectData): The lengths of object_data_label and object_class_ID vectors must be the same.");
    }

    std::vector<uint> pixel_UUIDs;
    std::vector<float> pixel_depth;
    uint width_pixels, height_pixels;
    renderAnnotationBuffers(pixel_UUIDs, pixel_depth, width_pixels, height_pixels);

    helios::annotation::writeLabelBoundingBoxes(annotated_context, pixel_UUIDs, make_int2(int(width_pixels), int(height_pixels)), object_data_label, object_class_ID, image_file, classes_txt_file, image_path, true,
                                                "Visualizer::writeImageBoundingBoxes_ObjectData");
}

void Visualizer::writeImageSegmentationMasks(const std::string &primitive_data_label, uint object_class_ID, const std::string &json_filename, const std::string &image_file, const std::vector<std::string> &data_attribute_labels, bool append_file) {
    writeImageSegmentationMasks(std::vector<std::string>{primitive_data_label}, std::vector<uint>{object_class_ID}, json_filename, image_file, data_attribute_labels, append_file);
}

void Visualizer::writeImageSegmentationMasks(const std::vector<std::string> &primitive_data_label, const std::vector<uint> &object_class_ID, const std::string &json_filename, const std::string &image_file,
                                             const std::vector<std::string> &data_attribute_labels, bool append_file) {
    const helios::Context *annotated_context = getContextForAnnotation("Visualizer::writeImageSegmentationMasks");
    if (primitive_data_label.size() != object_class_ID.size()) {
        helios_runtime_error("ERROR (Visualizer::writeImageSegmentationMasks): The lengths of primitive_data_label and object_class_ID vectors must be the same.");
    }

    std::vector<uint> pixel_UUIDs;
    std::vector<float> pixel_depth;
    uint width_pixels, height_pixels;
    renderAnnotationBuffers(pixel_UUIDs, pixel_depth, width_pixels, height_pixels);

    helios::annotation::writeLabelSegmentationMasks(annotated_context, pixel_UUIDs, make_int2(int(width_pixels), int(height_pixels)), primitive_data_label, object_class_ID, json_filename, image_file, data_attribute_labels, append_file, false,
                                                    "Visualizer::writeImageSegmentationMasks");
}

void Visualizer::writeImageSegmentationMasks_ObjectData(const std::string &object_data_label, uint object_class_ID, const std::string &json_filename, const std::string &image_file, const std::vector<std::string> &data_attribute_labels,
                                                        bool append_file) {
    writeImageSegmentationMasks_ObjectData(std::vector<std::string>{object_data_label}, std::vector<uint>{object_class_ID}, json_filename, image_file, data_attribute_labels, append_file);
}

void Visualizer::writeImageSegmentationMasks_ObjectData(const std::vector<std::string> &object_data_label, const std::vector<uint> &object_class_ID, const std::string &json_filename, const std::string &image_file,
                                                        const std::vector<std::string> &data_attribute_labels, bool append_file) {
    const helios::Context *annotated_context = getContextForAnnotation("Visualizer::writeImageSegmentationMasks_ObjectData");
    if (object_data_label.size() != object_class_ID.size()) {
        helios_runtime_error("ERROR (Visualizer::writeImageSegmentationMasks_ObjectData): The lengths of object_data_label and object_class_ID vectors must be the same.");
    }

    std::vector<uint> pixel_UUIDs;
    std::vector<float> pixel_depth;
    uint width_pixels, height_pixels;
    renderAnnotationBuffers(pixel_UUIDs, pixel_depth, width_pixels, height_pixels);

    helios::annotation::writeLabelSegmentationMasks(annotated_context, pixel_UUIDs, make_int2(int(width_pixels), int(height_pixels)), object_data_label, object_class_ID, json_filename, image_file, data_attribute_labels, append_file, true,
                                                    "Visualizer::writeImageSegmentationMasks_ObjectData");
}

void Visualizer::writeDepthImageData(const std::string &filename) {

    std::vector<float> depth_pixels;
    uint width_pixels, height_pixels;
    getDepthImage(depth_pixels, width_pixels, height_pixels);

    std::ofstream depth_file(filename);
    if (!depth_file.is_open()) {
        helios_runtime_error("ERROR (Visualizer::writeDepthImageData): Could not open file '" + filename + "' for writing.");
    }

    for (uint j = 0; j < height_pixels; j++) {
        for (uint i = 0; i < width_pixels; i++) {
            depth_file << depth_pixels.at(size_t(j) * size_t(width_pixels) + size_t(i)) << " ";
        }
        depth_file << "\n";
    }

    depth_file.close();
}

void Visualizer::writeDepthImageDataEXR(const std::string &filename) {

    std::vector<float> depth_pixels;
    uint width_pixels, height_pixels;
    getDepthImage(depth_pixels, width_pixels, height_pixels);

    helios::writeEXR(filename, width_pixels, height_pixels, depth_pixels);
}

void Visualizer::writeNormDepthImage(const std::string &filename, float max_depth) {
    makeContextCurrent("Visualizer::writeNormDepthImage");

    if (max_depth <= 0.f) {
        helios_runtime_error("ERROR (Visualizer::writeNormDepthImage): The maximum depth must be greater than zero, but " + std::to_string(max_depth) + " was given.");
    }

    std::vector<float> depth_pixels;
    uint width_pixels, height_pixels;
    getDepthImage(depth_pixels, width_pixels, height_pixels);

    // Background pixels and anything beyond the maximum depth are placed at the maximum depth
    float min_depth = max_depth;
    for (float &depth: depth_pixels) {
        if (depth < 0.f || depth > max_depth) {
            depth = max_depth;
        }
        min_depth = std::min(min_depth, depth);
    }

    // A scene with nothing nearer than the maximum depth has no depth range to normalize by; the image is then uniformly black, which is what "everything at the maximum depth" means.
    const float depth_range = max_depth - min_depth;

    // writeJPEG() takes its rows bottom-up, whereas the depth image is top-down
    std::vector<RGBcolor> pixel_data(depth_pixels.size());
    for (uint j = 0; j < height_pixels; j++) {
        const size_t output_row = size_t(height_pixels - 1 - j) * size_t(width_pixels);
        for (uint i = 0; i < width_pixels; i++) {
            const float depth = depth_pixels.at(size_t(j) * size_t(width_pixels) + size_t(i));
            const float brightness = (depth_range > 0.f) ? 1.f - (depth - min_depth) / depth_range : 0.f;
            pixel_data.at(output_row + i) = make_RGBcolor(brightness, brightness, brightness);
        }
    }

    writeJPEG(filename, width_pixels, height_pixels, pixel_data);
}

void Shader::initialize(const char *vertex_shader_file, const char *fragment_shader_file, Visualizer *visualizer_ptr, const char *geometry_shader_file) {
    // ~~~~~~~~~~~~~~~ COMPILE SHADERS ~~~~~~~~~~~~~~~~~~~~~~~~~//

    assert(checkerrors());

    // Create the shaders
    unsigned int VertexShaderID = glCreateShader(GL_VERTEX_SHADER);
    unsigned int FragmentShaderID = glCreateShader(GL_FRAGMENT_SHADER);
    unsigned int GeometryShaderID = 0;

    // Read the Vertex Shader code from the file
    std::string VertexShaderCode;
    std::ifstream VertexShaderStream(vertex_shader_file, std::ios::in);
    assert(VertexShaderStream.is_open());
    std::string Line;
    while (getline(VertexShaderStream, Line))
        VertexShaderCode += "\n" + Line;
    VertexShaderStream.close();

    // Read the Fragment Shader code from the file
    std::string FragmentShaderCode;
    std::ifstream FragmentShaderStream(fragment_shader_file, std::ios::in);
    assert(FragmentShaderStream.is_open());
    Line = "";
    while (getline(FragmentShaderStream, Line))
        FragmentShaderCode += "\n" + Line;
    FragmentShaderStream.close();

    // Read the Geometry Shader code from the file (if provided)
    std::string GeometryShaderCode;
    bool hasGeometryShader = (geometry_shader_file != nullptr);
    if (hasGeometryShader) {
        GeometryShaderID = glCreateShader(GL_GEOMETRY_SHADER);
        std::ifstream GeometryShaderStream(geometry_shader_file, std::ios::in);
        assert(GeometryShaderStream.is_open());
        Line = "";
        while (getline(GeometryShaderStream, Line))
            GeometryShaderCode += "\n" + Line;
        GeometryShaderStream.close();
    }

    // Compile Vertex Shader
    char const *VertexSourcePointer = VertexShaderCode.c_str();
    glShaderSource(VertexShaderID, 1, &VertexSourcePointer, nullptr);
    glCompileShader(VertexShaderID);

    assert(checkerrors());

    // check vertex‐shader compile status
    GLint compileOK = GL_FALSE;
    glGetShaderiv(VertexShaderID, GL_COMPILE_STATUS, &compileOK);
    if (compileOK != GL_TRUE) {
        GLint logLen = 0;
        glGetShaderiv(VertexShaderID, GL_INFO_LOG_LENGTH, &logLen);
        std::vector<char> log(logLen);
        glGetShaderInfoLog(VertexShaderID, logLen, nullptr, log.data());
        fprintf(stderr, "Vertex shader compilation failed:\n%s\n", log.data());
        throw std::runtime_error("vertex shader compile error");
    }

    // Compile Fragment Shader
    char const *FragmentSourcePointer = FragmentShaderCode.c_str();
    glShaderSource(FragmentShaderID, 1, &FragmentSourcePointer, nullptr);
    glCompileShader(FragmentShaderID);

    assert(checkerrors());

    // check fragment‐shader compile status
    compileOK = GL_FALSE;
    glGetShaderiv(FragmentShaderID, GL_COMPILE_STATUS, &compileOK);
    if (compileOK != GL_TRUE) {
        GLint logLen = 0;
        glGetShaderiv(FragmentShaderID, GL_INFO_LOG_LENGTH, &logLen);
        std::vector<char> log(logLen);
        glGetShaderInfoLog(FragmentShaderID, logLen, nullptr, log.data());
        fprintf(stderr, "Fragment shader compilation failed:\n%s\n", log.data());
        throw std::runtime_error("fragment shader compile error");
    }

    // Compile Geometry Shader (if provided)
    if (hasGeometryShader) {
        char const *GeometrySourcePointer = GeometryShaderCode.c_str();
        glShaderSource(GeometryShaderID, 1, &GeometrySourcePointer, nullptr);
        glCompileShader(GeometryShaderID);

        assert(checkerrors());

        // check geometry‐shader compile status
        compileOK = GL_FALSE;
        glGetShaderiv(GeometryShaderID, GL_COMPILE_STATUS, &compileOK);
        if (compileOK != GL_TRUE) {
            GLint logLen = 0;
            glGetShaderiv(GeometryShaderID, GL_INFO_LOG_LENGTH, &logLen);
            std::vector<char> log(logLen);
            glGetShaderInfoLog(GeometryShaderID, logLen, nullptr, log.data());
            fprintf(stderr, "Geometry shader compilation failed:\n%s\n", log.data());
            throw std::runtime_error("geometry shader compile error");
        }
    }

    // Link the program
    shaderID = glCreateProgram();
    glAttachShader(shaderID, VertexShaderID);
    glAttachShader(shaderID, FragmentShaderID);
    if (hasGeometryShader) {
        glAttachShader(shaderID, GeometryShaderID);
    }
    glLinkProgram(shaderID);

    assert(checkerrors());

    GLint linkOK = GL_FALSE;
    glGetProgramiv(shaderID, GL_LINK_STATUS, &linkOK);
    if (linkOK != GL_TRUE) {
        GLint logLen = 0;
        glGetProgramiv(shaderID, GL_INFO_LOG_LENGTH, &logLen);
        std::vector<char> log(logLen);
        glGetProgramInfoLog(shaderID, logLen, nullptr, log.data());
        fprintf(stderr, "Shader program link failed:\n%s\n", log.data());
        throw std::runtime_error("program link error");
    }

    assert(checkerrors());

    glDeleteShader(VertexShaderID);
    glDeleteShader(FragmentShaderID);
    if (hasGeometryShader) {
        glDeleteShader(GeometryShaderID);
    }

    assert(checkerrors());

    // ~~~~~~~~~~~ Create a Vertex Array Object (VAO) ~~~~~~~~~~//
    vertex_array_IDs.resize(GeometryHandler::all_geometry_types.size());
    glGenVertexArrays(GeometryHandler::all_geometry_types.size(), vertex_array_IDs.data());

    assert(checkerrors());

    // set up vertex buffers

    int i = 0;
    for (const auto &geometry_type: GeometryHandler::all_geometry_types) {
        glBindVertexArray(vertex_array_IDs.at(i));

        // 1st attribute buffer : vertex positions
        glBindBuffer(GL_ARRAY_BUFFER, visualizer_ptr->vertex_buffer.at(i));
        glEnableVertexAttribArray(0); // vertices
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, nullptr);

        // 2nd attribute buffer : vertex uv
        glBindBuffer(GL_ARRAY_BUFFER, visualizer_ptr->uv_buffer.at(i));
        glEnableVertexAttribArray(1); // uv
        glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 0, nullptr);

        // 3rd attribute buffer : face index
        glBindBuffer(GL_ARRAY_BUFFER, visualizer_ptr->face_index_buffer.at(i));
        glEnableVertexAttribArray(2); // face index
        glVertexAttribIPointer(2, 1, GL_INT, 0, nullptr);

        glBindBuffer(GL_ARRAY_BUFFER, visualizer_ptr->vertex_normal_buffer.at(i));
        glEnableVertexAttribArray(3); // per-vertex normal
        glVertexAttribPointer(3, 3, GL_FLOAT, GL_FALSE, 0, nullptr);

        i++;
    }

    glBindBuffer(GL_ARRAY_BUFFER, 0);

    assert(checkerrors());

    glUseProgram(shaderID);

    assert(checkerrors());

    // ~~~~~~~~~~~ Primary Shader Uniforms ~~~~~~~~~~//

    // Transformation Matrix
    transformMatrixUniform = glGetUniformLocation(shaderID, "MVP");

    // View and Projection Matrices (for sky geometry transformations)
    viewMatrixUniform = glGetUniformLocation(shaderID, "view");
    projectionMatrixUniform = glGetUniformLocation(shaderID, "projection");

    // Cascaded shadow map parameters
    shadowCascadeMatricesUniform = glGetUniformLocation(shaderID, "shadowCascadeMatrices");
    shadowCascadeFarDepthsUniform = glGetUniformLocation(shaderID, "shadowCascadeFarDepths");
    shadowCascadeTexelSizesUniform = glGetUniformLocation(shaderID, "shadowCascadeTexelSizes");
    cameraForwardUniform = glGetUniformLocation(shaderID, "cameraForward");

    // Texture Sampler
    textureUniform = glGetUniformLocation(shaderID, "textureSampler");

    // Shadow Map Sampler
    shadowmapUniform = glGetUniformLocation(shaderID, "shadowMap");
    glUniform1i(shadowmapUniform, 1);

    // Unit vector in the direction of the light (sun)
    lightDirectionUniform = glGetUniformLocation(shaderID, "lightDirection");
    glUniform3f(lightDirectionUniform, 0, 0, 1); // Default is directly above

    // Lighting model used for shading primitives
    lightingModelUniform = glGetUniformLocation(shaderID, "lightingModel");
    glUniform1i(lightingModelUniform, 0); // Default is none

    RboundUniform = glGetUniformLocation(shaderID, "Rbound");
    glUniform1i(RboundUniform, 0);

    // Lighting intensity factor
    lightIntensityUniform = glGetUniformLocation(shaderID, "lightIntensity");
    glUniform1f(lightIntensityUniform, 1.f);

    // Color of the directional light. Default matches Visualizer::light_color.
    lightColorUniform = glGetUniformLocation(shaderID, "lightColor");
    glUniform3f(lightColorUniform, 1.f, 0.9f, 0.8f);

    // Sphere, rectangle and disk light sources
    lightSourceCountUniform = glGetUniformLocation(shaderID, "lightSourceCount");
    glUniform1i(lightSourceCountUniform, 0); // Default is none
    lightSourcePositionTypeUniform = glGetUniformLocation(shaderID, "lightSourcePositionType");
    lightSourceAxisUUniform = glGetUniformLocation(shaderID, "lightSourceAxisU");
    lightSourceAxisVUniform = glGetUniformLocation(shaderID, "lightSourceAxisV");
    lightSourceRadianceUniform = glGetUniformLocation(shaderID, "lightSourceRadiance");

    // Shadow maps of the light sources, on unit 14. A sampler left on unit 0 would share it with a sampler of another type, which strict drivers refuse to
    // draw with.
    lightSourceShadowMapUniform = glGetUniformLocation(shaderID, "lightSourceShadowMap");
    if (lightSourceShadowMapUniform >= 0) {
        glUniform1i(lightSourceShadowMapUniform, 14);
    }
    lightSourceShadowDepthUniform = glGetUniformLocation(shaderID, "lightSourceShadowDepth");
    if (lightSourceShadowDepthUniform >= 0) {
        glUniform1i(lightSourceShadowDepthUniform, 15);
    }
    lightSourceShadowParametersUniform = glGetUniformLocation(shaderID, "lightSourceShadowParameters");

    // Multiplier applied to vertex-interpolated primitive colors
    colorBoostUniform = glGetUniformLocation(shaderID, "colorBoost");
    glUniform1f(colorBoostUniform, 1.5f); // Default brightens ordinary renders

    linearPipelineUniform = glGetUniformLocation(shaderID, "linearPipeline");
    glUniform1i(linearPipelineUniform, 1); // Default on; matches Visualizer::linear_pipeline_enabled

    exposureUniform = glGetUniformLocation(shaderID, "exposure");
    glUniform1f(exposureUniform, 1.f);

    cameraPositionUniform = glGetUniformLocation(shaderID, "cameraPosition");
    materialAmbientUniform = glGetUniformLocation(shaderID, "materialAmbient");
    materialDiffuseUniform = glGetUniformLocation(shaderID, "materialDiffuse");
    materialSpecularRoughnessUniform = glGetUniformLocation(shaderID, "materialSpecularRoughness");
    materialSpecularNUniform = glGetUniformLocation(shaderID, "materialSpecularN");
    ambientSkyColorUniform = glGetUniformLocation(shaderID, "ambientSkyColor");
    ambientGroundColorUniform = glGetUniformLocation(shaderID, "ambientGroundColor");
    smoothShadingUniform = glGetUniformLocation(shaderID, "smoothShading");
    glUniform1i(smoothShadingUniform, 1); // Default on; matches Visualizer::smooth_shading_enabled

    // Defaults match Visualizer::PhongMaterial and the default ambient colors, so that a shader
    // used before any per-frame uniform push still shades sensibly.
    glUniform1f(materialAmbientUniform, 1.0f);
    glUniform1f(materialDiffuseUniform, 0.8f);
    glUniform1f(materialSpecularRoughnessUniform, 0.25f);
    glUniform1f(materialSpecularNUniform, 1.5f);
    glUniform3f(ambientSkyColorUniform, 0.5f, 0.6f, 0.75f);
    glUniform3f(ambientGroundColorUniform, 0.35f, 0.3f, 0.22f);

    // Texture (u,v) rescaling factor
    uvRescaleUniform = glGetUniformLocation(shaderID, "uv_rescale");

    // Cache texture buffer uniform locations to avoid glGetUniformLocation during rendering
    // This prevents macOS OpenGL warnings about texture unit binding issues
    colorTextureObjectUniform = glGetUniformLocation(shaderID, "color_texture_object");
    normalTextureObjectUniform = glGetUniformLocation(shaderID, "normal_texture_object");
    textureFlagTextureObjectUniform = glGetUniformLocation(shaderID, "texture_flag_texture_object");
    textureIDTextureObjectUniform = glGetUniformLocation(shaderID, "texture_ID_texture_object");
    coordinateFlagTextureObjectUniform = glGetUniformLocation(shaderID, "coordinate_flag_texture_object");
    skyGeometryFlagTextureObjectUniform = glGetUniformLocation(shaderID, "sky_geometry_flag_texture_object");
    hiddenFlagTextureObjectUniform = glGetUniformLocation(shaderID, "hidden_flag_texture_object");
    geometryTypeUniform = glGetUniformLocation(shaderID, "geometryType");

    // Set the texture unit assignments for texture buffers
    if (colorTextureObjectUniform >= 0)
        glUniform1i(colorTextureObjectUniform, 3);
    if (normalTextureObjectUniform >= 0)
        glUniform1i(normalTextureObjectUniform, 4);
    if (textureFlagTextureObjectUniform >= 0)
        glUniform1i(textureFlagTextureObjectUniform, 5);
    if (textureIDTextureObjectUniform >= 0)
        glUniform1i(textureIDTextureObjectUniform, 6);
    if (coordinateFlagTextureObjectUniform >= 0)
        glUniform1i(coordinateFlagTextureObjectUniform, 7);
    if (skyGeometryFlagTextureObjectUniform >= 0)
        glUniform1i(skyGeometryFlagTextureObjectUniform, 2);
    if (hiddenFlagTextureObjectUniform >= 0)
        glUniform1i(hiddenFlagTextureObjectUniform, 8);

    materialIndexTextureObjectUniform = glGetUniformLocation(shaderID, "material_index_texture_object");
    if (materialIndexTextureObjectUniform >= 0)
        glUniform1i(materialIndexTextureObjectUniform, 10);

    phongMaterialTableUniform = glGetUniformLocation(shaderID, "phongMaterialTable");
    if (phongMaterialTableUniform >= 0)
        glUniform1i(phongMaterialTableUniform, 11);

    phongMaterialTableSizeUniform = glGetUniformLocation(shaderID, "phongMaterialTableSize");
    glUniform1i(phongMaterialTableSizeUniform, 0);

    // Normal maps: the texture array on unit 12 and the per-material layer table on unit 13. Only the primary (and line) fragment shader declares them.
    normalMapSamplerUniform = glGetUniformLocation(shaderID, "normalMapSampler");
    if (normalMapSamplerUniform >= 0)
        glUniform1i(normalMapSamplerUniform, 12);
    normalMapMaterialTableUniform = glGetUniformLocation(shaderID, "normalMapMaterialTable");
    if (normalMapMaterialTableUniform >= 0)
        glUniform1i(normalMapMaterialTableUniform, 13);
    normalMapsEnabledUniform = glGetUniformLocation(shaderID, "normalMapsEnabled");
    if (normalMapsEnabledUniform >= 0)
        glUniform1i(normalMapsEnabledUniform, 0);

    assert(checkerrors());

    initialized = true;
}

Shader::~Shader() {
    if (!initialized) {
        return;
    }
    glDeleteVertexArrays(vertex_array_IDs.size(), vertex_array_IDs.data());
    glDeleteProgram(shaderID);
}

void Shader::disableTextures() const {
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
}

void Shader::enableTextureMaps() const {
    glActiveTexture(GL_TEXTURE0);
    glUniform1i(textureUniform, 0);
    // glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    // glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
}

void Shader::enableTextureMasks() const {
    glActiveTexture(GL_TEXTURE0);
    glUniform1i(textureUniform, 0);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
}

void Shader::setTransformationMatrix(const glm::mat4 &matrix) const {
    glUniformMatrix4fv(transformMatrixUniform, 1, GL_FALSE, &matrix[0][0]);
}

void Shader::setViewMatrix(const glm::mat4 &matrix) const {
    glUniformMatrix4fv(viewMatrixUniform, 1, GL_FALSE, &matrix[0][0]);
}

void Shader::setProjectionMatrix(const glm::mat4 &matrix) const {
    glUniformMatrix4fv(projectionMatrixUniform, 1, GL_FALSE, &matrix[0][0]);
}

void Shader::setShadowCascades(const glm::mat4 *lookup_matrices, const float *far_depths, const float *texel_sizes, int cascade_count, const glm::vec3 &camera_forward) const {
    glUniformMatrix4fv(shadowCascadeMatricesUniform, cascade_count, GL_FALSE, &lookup_matrices[0][0][0]);
    glUniform1fv(shadowCascadeFarDepthsUniform, cascade_count, far_depths);
    glUniform1fv(shadowCascadeTexelSizesUniform, cascade_count, texel_sizes);
    glUniform3f(cameraForwardUniform, camera_forward.x, camera_forward.y, camera_forward.z);
}

void Shader::setLightDirection(const helios::vec3 &direction) const {
    glUniform3f(lightDirectionUniform, direction.x, direction.y, direction.z);
}

void Shader::setLightingModel(uint lightingmodel) const {
    glUniform1i(lightingModelUniform, lightingmodel);
}

void Shader::setLightIntensity(float lightintensity) const {
    glUniform1f(lightIntensityUniform, lightintensity);
}

void Shader::setLightColor(const helios::RGBcolor &color) const {
    glUniform3f(lightColorUniform, color.r, color.g, color.b);
}

void Shader::setLightSources(int light_count, const float *position_type, const float *axis_u, const float *axis_v, const float *radiance) const {
    glUniform1i(lightSourceCountUniform, light_count);
    if (light_count > 0) {
        glUniform4fv(lightSourcePositionTypeUniform, light_count, position_type);
        glUniform4fv(lightSourceAxisUUniform, light_count, axis_u);
        glUniform4fv(lightSourceAxisVUniform, light_count, axis_v);
        glUniform3fv(lightSourceRadianceUniform, light_count, radiance);
    }
}

void Shader::setLightSourceShadows(int light_count, const float *shadow_parameters) const {
    if (light_count > 0) {
        glUniform3fv(lightSourceShadowParametersUniform, light_count, shadow_parameters);
    }
}

void Shader::setLinearPipeline(bool enabled) const {
    glUniform1i(linearPipelineUniform, enabled ? 1 : 0);
}

void Shader::setExposure(float exposure) const {
    glUniform1f(exposureUniform, exposure);
}

void Shader::setCameraPositionUniform(const helios::vec3 &position) const {
    glUniform3f(cameraPositionUniform, position.x, position.y, position.z);
}

void Shader::setPhongMaterial(float ambient, float diffuse, float specular_roughness, float specular_n) const {
    glUniform1f(materialAmbientUniform, ambient);
    glUniform1f(materialDiffuseUniform, diffuse);
    glUniform1f(materialSpecularRoughnessUniform, specular_roughness);
    glUniform1f(materialSpecularNUniform, specular_n);
}

void Shader::setAmbientColors(const helios::RGBcolor &sky_color, const helios::RGBcolor &ground_color) const {
    glUniform3f(ambientSkyColorUniform, sky_color.r, sky_color.g, sky_color.b);
    glUniform3f(ambientGroundColorUniform, ground_color.r, ground_color.g, ground_color.b);
}

void Shader::setPhongMaterialTable(GLint table_size) const {
    glUniform1i(phongMaterialTableSizeUniform, table_size);
}

void Shader::setNormalMapsEnabled(bool enabled) const {
    if (normalMapsEnabledUniform >= 0) {
        glUniform1i(normalMapsEnabledUniform, enabled ? 1 : 0);
    }
}

void Shader::setSmoothShading(bool enabled) const {
    glUniform1i(smoothShadingUniform, enabled ? 1 : 0);
}

void Shader::setColorBoost(float colorboost) const {
    glUniform1f(colorBoostUniform, colorboost);
}

void Shader::useShader() const {
    glUseProgram(shaderID);
}

void Visualizer::framebufferResizeCallback(GLFWwindow *window, int width, int height) {
    if (width <= 0 || height <= 0) {
        return;
    }
    auto *viz = static_cast<Visualizer *>(glfwGetWindowUserPointer(window));
    if (viz != nullptr) {
        viz->Wframebuffer = static_cast<uint>(width);
        viz->Hframebuffer = static_cast<uint>(height);
    }
}

void Visualizer::windowResizeCallback(GLFWwindow *window, int width, int height) {
    if (width <= 0 || height <= 0) {
        return;
    }
    auto *viz = static_cast<Visualizer *>(glfwGetWindowUserPointer(window));
    if (viz != nullptr) {
        // The window size is in screen coordinates while the framebuffer is in pixels. On a
        // high-DPI display the two differ by the display's content scale, which is a property of
        // the monitor and cannot be changed by resizing the window, so the framebuffer size is
        // queried rather than assumed to match.
        int fbw, fbh;
        glfwGetFramebufferSize(window, &fbw, &fbh);
        viz->Wdisplay = static_cast<uint>(width);
        viz->Hdisplay = static_cast<uint>(height);
        // A minimized window reports a zero-sized framebuffer, which would otherwise be stored and
        // used as a divisor by the DPI scale and the watermark/colorbar aspect calculations.
        if (fbw > 0 && fbh > 0) {
            viz->Wframebuffer = static_cast<uint>(fbw);
            viz->Hframebuffer = static_cast<uint>(fbh);
        }
        viz->updateWatermark();
        viz->updateNavigationGizmo();
        // Events are polled for every window at once, so another Visualizer's context may be the current one
        viz->makeContextCurrent("Visualizer::windowResizeCallback");
        viz->transferBufferData();
    }
}

void Visualizer::updateWatermark() {
    if (!isWatermarkVisible) {
        if (watermark_ID != 0) {
            geometry_handler.deleteGeometry(watermark_ID);
            watermark_ID = 0;
        }
        return;
    }

    constexpr float texture_aspect = 675.f / 195.f; // image width / height

    float window_aspect = float(Wframebuffer) / float(Hframebuffer);
    float width = 0.07f * texture_aspect / window_aspect;

    // The watermark's geometry depends only on its width, so an unchanged width means the rectangle
    // already on screen is the one this call would produce. Rebuilding it anyway dirtied a primitive
    // on every frame, which alone was enough to deny transferBufferData() its "nothing changed" path.
    if (watermark_ID != 0 && width == watermark_built_width) {
        return;
    }

    if (watermark_ID != 0) {
        geometry_handler.deleteGeometry(watermark_ID);
    }
    std::string watermarkPath = helios::resolvePluginAsset("visualizer", "textures/Helios_watermark.png").string();
    // The watermark image is antialiased, so its alpha is blended rather than tested against a
    // threshold. Testing it discards exactly the partially-transparent pixels that smooth the
    // logo's edges, which is what made both the outer border and the black-on-white boundary
    // inside it look jagged.
    watermark_ID = addAlphaBlendedRectangleByCenter(make_vec3(0.75f * width, 0.95f, 0), make_vec2(width, 0.07), make_SphericalCoord(0, 0), watermarkPath.c_str(), COORDINATES_WINDOW_NORMALIZED);
    watermark_built_width = width;
}

void Visualizer::updateColorbar() {
    // Check if colorbar should be displayed
    if (colorbar_flag != 2) {
        // If disabled, delete geometry if it exists
        if (!colorbar_IDs.empty()) {
            geometry_handler.deleteGeometry(colorbar_IDs);
            colorbar_IDs.clear();
        }
        return;
    }

    // Calculate window aspect ratio
    float window_aspect = float(Wframebuffer) / float(Hframebuffer);

    // Apply aspect ratio correction to width to maintain intended aspect ratio
    // Formula: corrected_width = height * intended_aspect / window_aspect
    // This keeps the colorbar height constant in normalized coordinates while adjusting width
    float corrected_width = colorbar_size.y * colorbar_intended_aspect_ratio / window_aspect;

    // Rebuilding the colorbar deletes and re-adds every chip, border, tick mark and character
    // rectangle in it. This runs on every plotUpdate(), so on an unchanged scene it was marking a
    // hundred-odd primitives dirty each frame purely to restore identical geometry, which kept
    // transferBufferData() from ever taking its "nothing changed" path. The fingerprint covers
    // exactly the values addColorbarByCenter() reads, so it cannot go stale against a change that
    // would alter the result.
    std::vector<float> current_state{corrected_width,
                                     colorbar_size.y,
                                     colorbar_position.x,
                                     colorbar_position.y,
                                     colorbar_position.z,
                                     colorbar_fontcolor.r,
                                     colorbar_fontcolor.g,
                                     colorbar_fontcolor.b,
                                     float(colorbar_fontsize),
                                     float(colorbar_integer_data),
                                     colormap_current.getLowerLimit(),
                                     colormap_current.getUpperLimit()};
    current_state.insert(current_state.end(), colorbar_ticks.begin(), colorbar_ticks.end());

    if (!colorbar_IDs.empty() && current_state == colorbar_built_state && colorbar_title == colorbar_built_title) {
        return;
    }

    // Delete old colorbar geometry
    if (!colorbar_IDs.empty()) {
        geometry_handler.deleteGeometry(colorbar_IDs);
        colorbar_IDs.clear();
    }

    // Create new colorbar with aspect-corrected size
    colorbar_IDs = addColorbarByCenter(colorbar_title.c_str(), make_vec2(corrected_width, colorbar_size.y), colorbar_position, colorbar_fontcolor, colormap_current);

    colorbar_built_state = std::move(current_state);
    colorbar_built_title = colorbar_title;
}


bool lbutton_down = false;
bool rbutton_down = false;
bool mbutton_down = false;
double startX, startY;
double scrollX, scrollY;
bool scroll = false;

// Click detection state for navigation gizmo
double click_startX = 0.0, click_startY = 0.0;
bool potential_click = false;
const double click_threshold = 5.0; // Maximum mouse movement in pixels to register as click


void mouseCallback(GLFWwindow *window, int button, int action, int mods) {
    if (action == GLFW_PRESS) {
        glfwGetCursorPos(window, &startX, &startY);
    }
    if (button == GLFW_MOUSE_BUTTON_LEFT) {
        if (GLFW_PRESS == action) {
            lbutton_down = true;
            // Track potential click for gizmo interaction
            glfwGetCursorPos(window, &click_startX, &click_startY);
            potential_click = true;
        } else if (GLFW_RELEASE == action) {
            lbutton_down = false;
            // Check if this was a click (minimal movement) rather than a drag
            if (potential_click) {
                double releaseX, releaseY;
                glfwGetCursorPos(window, &releaseX, &releaseY);
                double dx_click = releaseX - click_startX;
                double dy_click = releaseY - click_startY;
                double movement = std::sqrt(dx_click * dx_click + dy_click * dy_click);

                if (movement < click_threshold) {
                    // This is a click - check if it hit the navigation gizmo
                    auto *visualizer = static_cast<Visualizer *>(glfwGetWindowUserPointer(window));
                    if (visualizer != nullptr) {
                        visualizer->handleGizmoClick(releaseX, releaseY);
                    }
                }
                potential_click = false;
            }
        }
    } else if (button == GLFW_MOUSE_BUTTON_MIDDLE) {
        if (GLFW_PRESS == action) {
            mbutton_down = true;
        } else if (GLFW_RELEASE == action) {
            mbutton_down = false;
        }
    } else if (button == GLFW_MOUSE_BUTTON_RIGHT) {
        if (GLFW_PRESS == action) {
            rbutton_down = true;
        } else if (GLFW_RELEASE == action) {
            rbutton_down = false;
        }
    }
}


void cursorCallback(GLFWwindow *window, double xpos, double ypos) {
    if (rbutton_down) {
        dx = xpos - startX;
        dy = ypos - startY;
    } else if (lbutton_down || mbutton_down) {
        dphi = scast<float>(xpos - startX);
        dtheta = scast<float>(ypos - startY);

        // If mouse moved too much during left button press, invalidate potential click
        if (potential_click && lbutton_down) {
            double dx_click = xpos - click_startX;
            double dy_click = ypos - click_startY;
            double movement = std::sqrt(dx_click * dx_click + dy_click * dy_click);
            if (movement >= click_threshold) {
                potential_click = false;
            }
        }
    } else {
        dphi = dtheta = 0.f;

        // Check for hover over navigation gizmo bubbles when no buttons are pressed
        auto *visualizer = static_cast<Visualizer *>(glfwGetWindowUserPointer(window));
        if (visualizer != nullptr) {
            visualizer->handleGizmoHover(xpos, ypos);
        }
    }
    startX = xpos;
    startY = ypos;
}


void scrollCallback(GLFWwindow *window, double xoffset, double yoffset) {
    dscroll = scast<float>(yoffset);
    scrollY = yoffset;
    if (yoffset > 0.0 || yoffset < 0.0) {
        scroll = true;
    } else {
        scroll = false;
    }
}


void Visualizer::getViewKeystrokes(vec3 &eye, vec3 &center) {
    vec3 forward = center - eye;
    forward = forward.normalize();

    vec3 right = cross(forward, vec3(0, 0, 1));
    right = right.normalize();

    vec3 up = cross(right, forward);
    up = up.normalize();

    SphericalCoord Spherical = cart2sphere(eye - center);
    float radius = Spherical.radius;
    float theta = Spherical.elevation;
    float phi = Spherical.azimuth;

    phi += PI_F * (dphi / 160.f);
    if (dtheta > 0 && theta + PI_F / 80.f < 0.49f * PI_F) {
        theta += PI_F * (dtheta / 120.f);
    } else if (dtheta < 0 && theta > -0.25 * PI_F) {
        theta += PI_F * (dtheta / 120.f);
    }
    dtheta = dphi = 0;
    if (dx != 0.f) {
        center -= 0.025f * dx * right;
    }
    if (dy != 0.f) {
        center += 0.025f * dy * up;
    }
    dx = dy = 0.f;
    if (scroll) {
        if (dscroll > 0.0f) {
            radius = (radius * 0.9f > minimum_view_radius) ? radius * 0.9f : minimum_view_radius;
        } else {
            radius *= 1.1f;
        }
    }
    scroll = false;

    auto *_window = scast<GLFWwindow *>(window);

    //----- Holding SPACEBAR -----//
    if (glfwGetKey(_window, GLFW_KEY_SPACE) == GLFW_PRESS) {
        // Move center to the left - SPACE + LEFT KEY
        if (glfwGetKey(_window, GLFW_KEY_LEFT) == GLFW_PRESS) {
            center.x += 0.1f * sin(phi);
            center.y += 0.1f * cos(phi);
        }
        // Move center to the right - SPACE + RIGHT KEY
        else if (glfwGetKey(_window, GLFW_KEY_RIGHT) == GLFW_PRESS) {
            center.x -= 0.1f * sin(phi);
            center.y -= 0.1f * cos(phi);
        }
        // Move center upward - SPACE + UP KEY
        else if (glfwGetKey(_window, GLFW_KEY_UP) == GLFW_PRESS) {
            center.z += 0.2f;
        }
        // Move center downward - SPACE + DOWN KEY
        else if (glfwGetKey(_window, GLFW_KEY_DOWN) == GLFW_PRESS) {
            center.z -= 0.2f;
        }

        //----- Not Holding SPACEBAR -----//
    } else {
        //   Orbit left - LEFT ARROW KEY
        if (glfwGetKey(_window, GLFW_KEY_LEFT) == GLFW_PRESS) {
            phi += PI_F / 40.f;
        }
        // Orbit right - RIGHT ARROW KEY
        else if (glfwGetKey(_window, GLFW_KEY_RIGHT) == GLFW_PRESS) {
            phi -= PI_F / 40.f;
        }

        // Increase Elevation - UP ARROW KEY
        else if (glfwGetKey(_window, GLFW_KEY_UP) == GLFW_PRESS) {
            if (theta + PI_F / 80.f < 0.49f * PI_F) {
                theta += PI_F / 80.f;
            }
        }
        // Decrease Elevation - DOWN ARROW KEY
        else if (glfwGetKey(_window, GLFW_KEY_DOWN) == GLFW_PRESS) {
            if (theta > -0.25 * PI_F) {
                theta -= PI_F / 80.f;
            }
        }

        //   Zoom in - "+" KEY
        if (glfwGetKey(_window, GLFW_KEY_EQUAL) == GLFW_PRESS) {
            radius = (radius * 0.9f > minimum_view_radius) ? radius * 0.9f : minimum_view_radius;
        }
        // Zoom out - "-" KEY
        else if (glfwGetKey(_window, GLFW_KEY_MINUS) == GLFW_PRESS) {
            radius *= 1.1;
        }
    }

    if (glfwGetKey(_window, GLFW_KEY_P) == GLFW_PRESS) {
        std::cout << "View is angle: (R,theta,phi)=(" << radius << "," << theta << "," << phi << ") at from position (" << camera_eye_location.x << "," << camera_eye_location.y << "," << camera_eye_location.z << ") looking at (" << center.x << ","
                  << center.y << "," << center.z << ")" << std::endl;
    }

    camera_eye_location = sphere2cart(make_SphericalCoord(radius, theta, phi)) + center;
}

void Visualizer::cullPointsByFrustum() {
    const std::vector<float> *vertex_data = geometry_handler.getVertexData_ptr(GeometryHandler::GEOMETRY_TYPE_POINT);
    if (!vertex_data || vertex_data->empty()) {
        return;
    }

    std::vector<glm::vec4> frustum_planes = extractFrustumPlanes();

    // One pass over the geometry: a point's slot in the vertex array is recorded in its index map, so
    // the point is read from there directly. Searching the UUID list for the i-th point instead is
    // both quadratic in the point count and wrong, because the UUID map iterates in hash order rather
    // than insertion order.
    for (const size_t UUID: geometry_handler.getAllGeometryIDs()) {
        const auto &index_map = geometry_handler.getIndexMap(UUID);
        if (index_map.geometry_type != GeometryHandler::GEOMETRY_TYPE_POINT) {
            continue;
        }
        const size_t v = index_map.vertex_index;
        const glm::vec3 point(vertex_data->at(v), vertex_data->at(v + 1), vertex_data->at(v + 2));

        bool inside_frustum = true;
        for (const auto &plane: frustum_planes) {
            // Plane equation: ax + by + cz + d = 0
            // Point is outside if dot(plane.xyz, point) + plane.w < 0
            if (glm::dot(glm::vec3(plane), point) + plane.w < 0) {
                inside_frustum = false;
                break;
            }
        }
        geometry_handler.setVisibility(UUID, inside_frustum);
    }
}

void Visualizer::cullPointsByDistance(float maxDistance, float lodFactor) {
    const std::vector<float> *vertex_data = geometry_handler.getVertexData_ptr(GeometryHandler::GEOMETRY_TYPE_POINT);
    if (!vertex_data || vertex_data->empty()) {
        return;
    }
    const std::vector<char> *visible_flags = geometry_handler.getVisibilityFlagData_ptr(GeometryHandler::GEOMETRY_TYPE_POINT);

    glm::vec3 camera_pos(camera_eye_location.x, camera_eye_location.y, camera_eye_location.z);

    // The size each point was added with, carried over from the last pass. A point seen for the first time has not been
    // enlarged yet, so its stored size is that size. Rebuilding the map each pass also drops points that no longer exist.
    std::unordered_map<size_t, float> base_sizes;
    base_sizes.reserve(point_base_sizes.size());

    // Apply distance-based culling with level-of-detail and adaptive sizing. This runs after the
    // frustum pass and only ever hides points: a point the frustum pass has already culled stays
    // culled.
    for (const size_t UUID: geometry_handler.getAllGeometryIDs()) {
        const auto &index_map = geometry_handler.getIndexMap(UUID);
        if (index_map.geometry_type != GeometryHandler::GEOMETRY_TYPE_POINT) {
            continue;
        }

        const auto known_base_size = point_base_sizes.find(UUID);
        float base_size = (known_base_size != point_base_sizes.end()) ? known_base_size->second : geometry_handler.getSize(UUID);
        if (base_size <= 0) {
            base_size = 1.0f;
        }
        base_sizes[UUID] = base_size;
        const size_t v = index_map.vertex_index;
        const size_t i = v / 3;
        const glm::vec3 point(vertex_data->at(v), vertex_data->at(v + 1), vertex_data->at(v + 2));

        float distance = glm::length(point - camera_pos);
        bool should_render = true;
        float adaptive_size = 1.0f; // Default point size

        // Cull points beyond max distance
        if (distance > maxDistance) {
            should_render = false;
        }
        // Apply level-of-detail culling and adaptive sizing
        else if (distance > maxDistance * 0.3f) { // Start LOD at 30% of max distance
            float distance_ratio = distance / maxDistance;
            float lod_threshold = distance_ratio * lodFactor;

            // Cull every Nth point based on distance
            if ((i % static_cast<size_t>(std::max(1.0f, lod_threshold))) != 0) {
                should_render = false;
            } else {
                // For distant points that we keep, increase their size to maintain visual coverage
                adaptive_size = 1.0f + (distance_ratio * 3.0f); // Scale up to 4x size for far points
            }
        }

        const bool currently_visible = visible_flags->at(index_map.visible_index) != 0;
        geometry_handler.setVisibility(UUID, currently_visible && should_render);
        if (currently_visible && should_render) {
            // Apply adaptive sizing to maintain visual quality, always from the size the point was added with. Written only
            // when it changes, so that a static view does not mark every point for re-upload.
            const float adapted_size = base_size * adaptive_size;
            if (geometry_handler.getSize(UUID) != adapted_size) {
                geometry_handler.setSize(UUID, adapted_size);
            }
        }
    }

    point_base_sizes = std::move(base_sizes);
}

void Visualizer::updatePointCulling() {
    // Update total point count
    points_total_count = geometry_handler.getPointCount();

    // Only perform culling if enabled and we have enough points
    if (!point_culling_enabled || points_total_count < point_culling_threshold) {
        points_rendered_count = points_total_count;
        last_culling_time_ms = 0;
        return;
    }

    // Measure culling performance
    auto start_time = std::chrono::high_resolution_clock::now();

    // Apply frustum culling first
    cullPointsByFrustum();

    // Calculate max distance if not set
    float max_distance = point_max_render_distance;
    if (max_distance <= 0) {
        helios::vec2 xbounds, ybounds, zbounds;
        geometry_handler.getDomainBoundingBox(xbounds, ybounds, zbounds);
        float scene_size = std::max({xbounds.y - xbounds.x, ybounds.y - ybounds.x, zbounds.y - zbounds.x});
        max_distance = scene_size * 5.0f; // Render points up to 5x scene size
    }

    // Apply distance-based culling with configurable parameters
    cullPointsByDistance(max_distance, point_lod_factor);

    // Update metrics: the points that survived both passes.
    points_rendered_count = 0;
    const std::vector<char> *visible_flags = geometry_handler.getVisibilityFlagData_ptr(GeometryHandler::GEOMETRY_TYPE_POINT);
    for (const size_t UUID: geometry_handler.getAllGeometryIDs()) {
        const auto &index_map = geometry_handler.getIndexMap(UUID);
        if (index_map.geometry_type == GeometryHandler::GEOMETRY_TYPE_POINT && visible_flags->at(index_map.visible_index) != 0) {
            points_rendered_count++;
        }
    }

    auto end_time = std::chrono::high_resolution_clock::now();
    last_culling_time_ms = std::chrono::duration<float, std::milli>(end_time - start_time).count();
}

std::vector<glm::vec4> Visualizer::extractFrustumPlanes() const {
    std::vector<glm::vec4> planes(6);

    // Extract frustum planes from the MVP matrix
    glm::mat4 mvp = cameraProjectionMatrix * cameraViewMatrix;

    // Left plane
    planes[0] = glm::vec4(mvp[0][3] + mvp[0][0], mvp[1][3] + mvp[1][0], mvp[2][3] + mvp[2][0], mvp[3][3] + mvp[3][0]);
    // Right plane
    planes[1] = glm::vec4(mvp[0][3] - mvp[0][0], mvp[1][3] - mvp[1][0], mvp[2][3] - mvp[2][0], mvp[3][3] - mvp[3][0]);
    // Bottom plane
    planes[2] = glm::vec4(mvp[0][3] + mvp[0][1], mvp[1][3] + mvp[1][1], mvp[2][3] + mvp[2][1], mvp[3][3] + mvp[3][1]);
    // Top plane
    planes[3] = glm::vec4(mvp[0][3] - mvp[0][1], mvp[1][3] - mvp[1][1], mvp[2][3] - mvp[2][1], mvp[3][3] - mvp[3][1]);
    // Near plane
    planes[4] = glm::vec4(mvp[0][3] + mvp[0][2], mvp[1][3] + mvp[1][2], mvp[2][3] + mvp[2][2], mvp[3][3] + mvp[3][2]);
    // Far plane
    planes[5] = glm::vec4(mvp[0][3] - mvp[0][2], mvp[1][3] - mvp[1][2], mvp[2][3] - mvp[2][2], mvp[3][3] - mvp[3][2]);

    // Normalize the planes
    for (auto &plane: planes) {
        float length = glm::length(glm::vec3(plane));
        if (length > 0) {
            plane /= length;
        }
    }

    return planes;
}

void Visualizer::setPointCullingEnabled(bool enabled) {
    rendered_frame_is_current = false; // changes what is drawn
    point_culling_enabled = enabled;
}

void Visualizer::setPointCullingThreshold(size_t threshold) {
    rendered_frame_is_current = false; // changes what is drawn
    point_culling_threshold = threshold;
}

void Visualizer::setPointMaxRenderDistance(float distance) {
    rendered_frame_is_current = false; // changes what is drawn
    point_max_render_distance = distance;
}

void Visualizer::setPointLODFactor(float factor) {
    rendered_frame_is_current = false; // changes what is drawn
    point_lod_factor = factor;
}

void Visualizer::getPointRenderingMetrics(size_t &total_points, size_t &rendered_points, float &culling_time_ms) const {
    makeContextCurrent("Visualizer::getPointRenderingMetrics");
    total_points = points_total_count;
    rendered_points = points_rendered_count;
    culling_time_ms = last_culling_time_ms;
}

std::string errorString(GLenum err) {
    std::string message;
    message.assign("");

    if (err == GL_INVALID_ENUM) {
        message.assign("GL_INVALID_ENUM - An unacceptable value is specified for an enumerated argument.");
    } else if (err == GL_INVALID_VALUE) {
        message.assign("GL_INVALID_VALUE - A numeric argument is out of range.");
    } else if (err == GL_INVALID_OPERATION) {
        message.assign("GL_INVALID_OPERATION - The specified operation is not allowed in the current state.");
    } else if (err == GL_STACK_OVERFLOW) {
        message.assign("GL_STACK_OVERFLOW - This command would cause a stack overflow.");
    } else if (err == GL_STACK_UNDERFLOW) {
        message.assign("GL_STACK_UNDERFLOW - This command would cause a stack underflow.");
    } else if (err == GL_OUT_OF_MEMORY) {
        message.assign("GL_OUT_OF_MEMORY - There is not enough memory left to execute the command.");
    } else if (err == GL_TABLE_TOO_LARGE) {
        message.assign("GL_TABLE_TOO_LARGE - The specified table exceeds the implementation's maximum supported table size.");
    }

    return message;
}

int checkerrors() {
    GLenum err;
    int err_count = 0;
    while ((err = glGetError()) != GL_NO_ERROR) {
        std::cerr << "glError #" << err_count << ": " << errorString(err) << std::endl;
        err_count++;
    }
    if (err_count > 0) {
        return 0;
    } else {
        return 1;
    }
}

// Safe error checking that throws exceptions instead of using assert
void check_opengl_errors_safe(const std::string &context) {
    if (!checkerrors()) {
        helios_runtime_error("ERROR (Visualizer): OpenGL errors detected in " + context + ". Check console output for specific error details.");
    }
}
