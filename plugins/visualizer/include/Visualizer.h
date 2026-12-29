/** \file "Visualizer.h" Visualizer header.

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

#ifndef HELIOS_VISUALIZER
#define HELIOS_VISUALIZER

#include "Context.h"

// GLM Libraries (math-related functions for graphics)
#define GLM_FORCE_RADIANS
#ifndef APIENTRY
#define APIENTRY
#endif
// GLEW must precede any header that pulls in <GL/gl.h> (glfw3.h does). This header declares
// members of OpenGL 1.5+ types such as GLsizeiptr, which the <GL/gl.h> Windows ships is frozen
// at OpenGL 1.1 and does not define -- so without this the header only compiles in a
// translation unit that happened to include glew itself first.
#include <GL/glew.h>
#include <GLFW/glfw3.h>
#include "glm/glm.hpp"
#include "glm/gtc/matrix_transform.hpp"
#include "glm/gtx/transform.hpp"

#include "GeometryHandler.h"

class Visualizer;

namespace helios {
    // Path-traced rendering (src/PathTracer.h, internal to the plug-in)
    struct PathTracerCamera;
    struct PathTracerPrimitive;
    struct PathTracerCache;
} // namespace helios


/**
 * \brief Validates the given texture file.
 *
 * This function checks whether the provided texture file can be used for loading a texture.
 * If the pngonly flag is set to true, the function specifically validates for PNG file formats.
 *
 * \param[in] texture_file The path to the texture file to validate, resolved with helios::tryResolveFilePath().
 * \param[in] pngonly [optional] If true, only validates the file for PNG format. Defaults to false.
 * \return True if the texture file is valid, false otherwise.
 */
bool validateTextureFile(const std::string &texture_file, bool pngonly = false);

//! Callback function for mouse button presses
void mouseCallback(GLFWwindow *window, int button, int action, int mods);

//! Callback function for mouse cursor movements
void cursorCallback(GLFWwindow *window, double x, double y);

//! Callback function for mouse scroll
void scrollCallback(GLFWwindow *window, double xoffset, double yoffset);

//! Glyph object - 2D matrix shape
class Glyph {
public:
    Glyph() = default;
    Glyph(const helios::uint2 &size, const std::vector<std::vector<unsigned char>> &data) : size(size), data(data) {
    }
    helios::uint2 size;
    std::vector<std::vector<unsigned char>> data;
};

//! OpenGL Shader data structure
struct Shader {

    //! Disable texture maps and color fragments by interpolating vertex colors
    void disableTextures() const;

    //! Enable texture maps and color fragments using an RGB texture map
    void enableTextureMaps() const;

    //! Enable texture masks and color fragments by interpolating vertex colors
    void enableTextureMasks() const;

    //! Set the shader transformation matrix, i.e., the Affine transformation applied to all vertices
    void setTransformationMatrix(const glm::mat4 &matrix) const;

    //! Set the view matrix for camera transformations
    void setViewMatrix(const glm::mat4 &matrix) const;

    //! Set the projection matrix for camera perspective
    void setProjectionMatrix(const glm::mat4 &matrix) const;

    //! Set the cascaded shadow map parameters used to look up shadows
    /**
     * \param[in] lookup_matrices Per-cascade matrices taking world coordinates to shadow-map texture coordinates and depth in [0,1].
     * \param[in] far_depths Per-cascade far boundary, measured as distance along the camera's viewing direction.
     * \param[in] texel_sizes Per-cascade world-space width of one shadow-map texel.
     * \param[in] cascade_count Number of entries in each of the arrays above.
     * \param[in] camera_forward Unit vector along the camera's viewing direction.
     */
    void setShadowCascades(const glm::mat4 *lookup_matrices, const float *far_depths, const float *texel_sizes, int cascade_count, const glm::vec3 &camera_forward) const;

    //! Set the direction of the light (sun)
    void setLightDirection(const helios::vec3 &direction) const;

    //! Set the lighting model
    void setLightingModel(uint lightingmodel) const;

    //! Set the intensity of the light source
    void setLightIntensity(float lightintensity) const;

    //! Set the color of the directional light
    void setLightColor(const helios::RGBcolor &color) const;

    //! Set the sphere, rectangle and disk light sources
    /**
     * \param[in] light_count Number of light sources, which is the number of entries in each of the arrays below.
     * \param[in] position_type Four floats per light: the (x,y,z) position of its center, and its type as a Visualizer::LightSourceType.
     * \param[in] axis_u Four floats per light: the unit vector along its local x-axis, and its half-length along that axis (the radius of a sphere or disk).
     * \param[in] axis_v Four floats per light: the unit vector along its local y-axis, and its half-length along that axis (the radius of a sphere or disk).
     * \param[in] radiance Three floats per light: its color times its intensity.
     */
    void setLightSources(int light_count, const float *position_type, const float *axis_u, const float *axis_v, const float *radiance) const;

    //! Set where the shadow map of each light source is, for the shader that looks the shadows up
    /**
     * \param[in] light_count Number of light sources, which is the number of entries in the array below.
     * \param[in] shadow_parameters Three floats per light: the first of the six layers of the light source shadow map that hold its shadows, or -1 if it casts
     * none; the distance that a stored depth of 1 stands for; and the width of one texel of the map at unit distance from the light.
     */
    void setLightSourceShadows(int light_count, const float *shadow_parameters) const;

    //! Set the multiplier applied to vertex-interpolated primitive colors
    /**
     * \param[in] colorboost Multiplier applied to vertex colors in the fragment shader.
     */
    void setColorBoost(float colorboost) const;

    //! Enable or disable the linear-light rendering pipeline
    /**
     * \param[in] enabled True to decode albedo to linear light, tone-map, and re-encode to sRGB; false to write shaded values directly.
     */
    void setLinearPipeline(bool enabled) const;

    //! Set the exposure applied in linear light before tone mapping
    /**
     * \param[in] exposure Linear exposure multiplier. Has no effect when the linear pipeline is disabled.
     */
    void setExposure(float exposure) const;

    //! Set the camera position in world space, used to form the view vector for the specular term
    void setCameraPositionUniform(const helios::vec3 &position) const;

    //! Set the global material parameters of the Phong lighting model
    /**
     * \param[in] ambient Ambient reflectance weight.
     * \param[in] diffuse Diffuse reflectance weight.
     * \param[in] specular_roughness GGX roughness (alpha) of the specular highlight.
     * \param[in] specular_n Refractive index of the surface, which sets its Fresnel reflectance (1 for no highlight).
     */
    void setPhongMaterial(float ambient, float diffuse, float specular_roughness, float specular_n) const;

    //! Set the hemispheric ambient sky and ground colors
    void setAmbientColors(const helios::RGBcolor &sky_color, const helios::RGBcolor &ground_color) const;

    //! Enable or disable smooth (interpolated per-vertex) normals
    void setSmoothShading(bool enabled) const;

    //! Bind the packed per-material Phong parameter table
    void setPhongMaterialTable(GLint table_size) const;

    //! Enable or disable normal and bump maps in the fragment shader
    /**
     * \param[in] enabled True when normal maps are enabled and at least one is loaded
     */
    void setNormalMapsEnabled(bool enabled) const;

    //! Set shader as current
    void useShader() const;

    //! Initialize the shader
    /**
     * \param[in] vertex_shader_file Name of vertex shader file to be used by OpenGL in rendering graphics
     * \param[in] fragment_shader_file Name of fragment shader file to be used by OpenGL in rendering graphics
     * \param[in] visualizer_ptr Pointer to the Visualizer class
     * \param[in] geometry_shader_file [optional] Name of geometry shader file to be used by OpenGL in rendering graphics (default is nullptr for no geometry shader)
     */
    void initialize(const char *vertex_shader_file, const char *fragment_shader_file, Visualizer *visualizer_ptr, const char *geometry_shader_file = nullptr);

    ~Shader();

    // Primary Shader
    uint shaderID;
    GLint textureUniform;
    GLint shadowmapUniform;
    GLint transformMatrixUniform;
    GLint viewMatrixUniform;
    GLint projectionMatrixUniform;
    GLint shadowCascadeMatricesUniform;
    GLint shadowCascadeFarDepthsUniform;
    GLint shadowCascadeTexelSizesUniform;
    GLint cameraForwardUniform;
    GLint lightDirectionUniform;
    GLint lightingModelUniform;
    GLint RboundUniform;
    GLint lightIntensityUniform;
    GLint lightColorUniform;
    GLint lightSourceCountUniform;
    GLint lightSourcePositionTypeUniform;
    GLint lightSourceAxisUUniform;
    GLint lightSourceAxisVUniform;
    GLint lightSourceRadianceUniform;
    GLint lightSourceShadowMapUniform;
    GLint lightSourceShadowDepthUniform;
    GLint lightSourceShadowParametersUniform;
    GLint colorBoostUniform;
    GLint linearPipelineUniform;
    GLint exposureUniform;
    GLint cameraPositionUniform;
    GLint materialAmbientUniform;
    GLint materialDiffuseUniform;
    GLint materialSpecularRoughnessUniform;
    GLint materialSpecularNUniform;
    GLint ambientSkyColorUniform;
    GLint ambientGroundColorUniform;
    GLint smoothShadingUniform;
    GLint phongMaterialTableUniform;
    GLint phongMaterialTableSizeUniform;
    GLint materialIndexTextureObjectUniform;
    GLint normalMapSamplerUniform;
    GLint normalMapMaterialTableUniform;
    GLint normalMapsEnabledUniform;
    std::vector<GLuint> vertex_array_IDs;
    GLint uvRescaleUniform;

    // Texture buffer uniform locations (cached to avoid glGetUniformLocation during rendering)
    GLint colorTextureObjectUniform;
    GLint normalTextureObjectUniform;
    GLint textureFlagTextureObjectUniform;
    GLint textureIDTextureObjectUniform;
    GLint coordinateFlagTextureObjectUniform;
    GLint skyGeometryFlagTextureObjectUniform;
    GLint hiddenFlagTextureObjectUniform;

    //! Location of the geometry type index uniform, which only the annotation pass shader declares
    GLint geometryTypeUniform;

    //! Indicates whether initialize() has been successfully called
    bool initialized = false;
};

//! RGB color map
struct Colormap {

    Colormap() : cmapsize(0), minval(0.0f), maxval(1.0f) {};

    Colormap(const std::vector<helios::RGBcolor> &ctable, const std::vector<float> &clocs, int size, float minval_, float maxval_) : cmapsize(size), minval(minval_), maxval(maxval_) {
        set(ctable, clocs, size, minval_, maxval_);
    }

    void set(const std::vector<helios::RGBcolor> &ctable, const std::vector<float> &clocs, int size, float a_minval, float a_maxval) {
        cmapsize = size;
        minval = a_minval;
        maxval = a_maxval;

        size_t Ncolors = ctable.size();

        assert(clocs.size() == Ncolors && minval < maxval);

        cmap.resize(Ncolors);

        std::vector<float> cinds;
        cinds.resize(Ncolors);

        for (uint i = 0; i < Ncolors; i++) {
            cinds.at(i) = clocs.at(i) * static_cast<float>(cmapsize - 1);
        }

        cmap.resize(cmapsize);
        for (uint c = 0; c < Ncolors - 1; c++) {
            float cmin = cinds.at(c);
            float cmax = cinds.at(c + 1);

            for (uint i = 0; i < cmapsize; i++) {
                auto i_f = static_cast<float>(i);

                if (i_f >= cmin && i_f <= cmax) {
                    cmap.at(i).r = ctable.at(c).r + (i_f - cmin) / (cmax - cmin) * (ctable.at(c + 1).r - ctable.at(c).r);
                    cmap.at(i).g = ctable.at(c).g + (i_f - cmin) / (cmax - cmin) * (ctable.at(c + 1).g - ctable.at(c).g);
                    cmap.at(i).b = ctable.at(c).b + (i_f - cmin) / (cmax - cmin) * (ctable.at(c + 1).b - ctable.at(c).b);
                }
            }
        }
    }

    [[nodiscard]] helios::RGBcolor query(float x) const {
        assert(cmapsize > 0 && !cmap.empty());

        helios::RGBcolor color;

        uint color_ind;
        if (minval == maxval) {
            color_ind = 0;
        } else {
            float normalized_pos = (x - minval) / (maxval - minval) * float(cmapsize - 1);

            // Handle values below minimum range
            if (normalized_pos < 0) {
                color_ind = 0;
            }
            // Handle values above maximum range
            else if (normalized_pos > float(cmapsize - 1)) {
                color_ind = cmapsize - 1;
            }
            // Handle values within range
            else {
                color_ind = std::round(normalized_pos);
            }
        }

        color.r = cmap.at(color_ind).r;
        color.g = cmap.at(color_ind).g;
        color.b = cmap.at(color_ind).b;

        return color;
    }

    void setRange(float min, float max) {
        minval = min;
        maxval = max;
    }

    [[nodiscard]] helios::vec2 getRange() const {
        return {minval, maxval};
    }

    [[nodiscard]] float getLowerLimit() const {
        return minval;
    }

    [[nodiscard]] float getUpperLimit() const {
        return maxval;
    }

private:
    std::vector<helios::RGBcolor> cmap;
    unsigned int cmapsize;
    float minval, maxval;
};

//! Reads a JPEG file and extracts its pixel data.
/**
 * This function reads a JPEG file from the specified path, decodes it into RGB pixel data,
 * and populates the provided texture vector with RGBA (Red, Green, Blue, Alpha) values.
 * Each pixel in the texture is represented as four unsigned bytes, with the alpha channel
 * always set to 255 (opaque). The function also outputs the height and width of the image.
 *
 * \param[in] filename The path to the JPEG file to read.
 * \param[out] texture Vector that will be populated with the decoded RGBA pixel data.
 * \param[out] height Reference to store the height of the read image.
 * \param[out] width Reference to store the width of the read image.
 * \return Always returns 0 upon completion.
 */
int read_JPEG_file(const char *filename, std::vector<unsigned char> &texture, uint &height, uint &width);

//! Writes an image to a JPEG file.
/**
 * This function captures the current framebuffer content, converts it into a JPEG-compatible
 * data structure, and writes it to the specified file.
 *
 * \param[in] filename The path to the output JPEG file.
 * \param[in] width The width of the image to be written.
 * \param[in] height The height of the image to be written.
 * \param[in] print_messages [optional] If true, outputs status messages to the console. Defaults to false.
 * \return An integer indicating success (1) or failure (0) of the writing operation.
 */
int write_JPEG_file(const char *filename, uint width, uint height, bool buffers_swapped_since_render, bool print_messages);

//! Writes image data to a JPEG file.
/**
 * This function saves the given image data as a JPEG file to the specified filename,
 * with the provided width and height. Optionally, it can print status messages
 * to the console during the process.
 *
 * \param[in] filename The name of the file where the image will be saved.
 * \param[in] width The width of the image in pixels.
 * \param[in] height The height of the image in pixels.
 * \param[in] data A vector containing the RGB color data for the image.
 * \param[in] print_messages [optional] Whether to print status messages to the console. Defaults to false.
 * \return Returns 1 if the file was successfully written.
 */
int write_JPEG_file(const char *filename, uint width, uint height, const std::vector<helios::RGBcolor> &data, bool print_messages);

//! Writes an image to a PNG file.
/**
 * This function captures the current framebuffer content, converts it into a PNG-compatible
 * data structure, and writes it to the specified file.
 *
 * \param[in] filename The path to the output PNG file.
 * \param[in] width The width of the image to be written.
 * \param[in] height The height of the image to be written.
 * \param[in] buffers_swapped_since_render Flag indicating whether buffers have been swapped since last render.
 * \param[in] transparent_background If true, writes with alpha transparency; if false, writes opaque RGB data.
 * \param[in] print_messages [optional] If true, outputs status messages to the console. Defaults to false.
 * \return An integer indicating success (1) or failure (0) of the writing operation.
 */
int write_PNG_file(const char *filename, uint width, uint height, bool buffers_swapped_since_render, bool transparent_background, bool print_messages);

//! Writes image data to a PNG file.
/**
 * This function saves the given image data as a PNG file to the specified filename,
 * with the provided width and height. Optionally, it can print status messages
 * to the console during the process.
 *
 * \param[in] filename The name of the file where the image will be saved.
 * \param[in] width The width of the image in pixels.
 * \param[in] height The height of the image in pixels.
 * \param[in] data A vector containing the RGBA color data for the image.
 * \param[in] print_messages [optional] Whether to print status messages to the console. Defaults to false.
 * \return Returns 1 if the file was successfully written.
 */
int write_PNG_file(const char *filename, uint width, uint height, const std::vector<helios::RGBAcolor> &data, bool print_messages);

//! Reads a PNG file and extracts its pixel data.
/**
 * This function loads a PNG file and processes its pixel data into a texture format.
 * It also retrieves the dimensions of the image.
 *
 * \param[in] filename Path to the PNG file to be read.
 * \param[out] texture Vector to store the extracted RGBA pixel data as unsigned char values.
 * \param[out] height Variable to store the height (in pixels) of the loaded image.
 * \param[out] width Variable to store the width (in pixels) of the loaded image.
 */
void read_png_file(const char *filename, std::vector<unsigned char> &texture, uint &height, uint &width);

//! Class for visualization of simulation results
class Visualizer {
public:
    //! forbid the default constructor
    Visualizer() = delete;

    //! Visualizer constructor
    /**
     * \param[in] Wdisplay Width of the display window in pixels, and assumes default window aspect ratio of 1.25
     */
    explicit Visualizer(uint Wdisplay);

    //! Visualizer constructor
    /**
     * \param[in] Wdisplay Width of the display window in pixels
     * \param[in] Hdisplay Height of the display window in pixels
     */
    Visualizer(uint Wdisplay, uint Hdisplay);

    //! Constructs a Visualizer object with the specified display dimensions and anti-aliasing settings.
    /**
     * \param[in] Wdisplay Width of the display in pixels.
     * \param[in] Hdisplay Height of the display in pixels.
     * \param[in] aliasing_samples Number of anti-aliasing samples to use.
     */
    Visualizer(uint Wdisplay, uint Hdisplay, int aliasing_samples);

    //! Visualizer constructor with option to remove window decorations (e.g., header bar, trim). This is a workaround for an error that occurs on Linux systems when printing the window to a JPEG image (printWindow). Once a fix is found, this
    //! function will likely be removed
    /**
     * \param[in] Wdisplay Width of the display in pixels.
     * \param[in] Hdisplay Height of the display in pixels.
     * \param[in] aliasing_samples Number of anti-aliasing samples to use.
     * \param[in] window_decorations Flag to remove window decorations.
     * \param[in] headless If true, initializes the visualizer without opening a window.
     */
    Visualizer(uint Wdisplay, uint Hdisplay, int aliasing_samples, bool window_decorations, bool headless);

    //! Visualizer destructor
    ~Visualizer();

    //! Visualizer self-test routine
    static int selfTest(int argc = 0, char **argv = nullptr);

    //! Enable standard output from this plug-in (default)
    void enableMessages();

    //! Disable standard output from this plug-in
    void disableMessages();

    //! Coordinate system to be used when specifying spatial coordinates
    enum CoordinateSystem {
        //! Coordinates are normalized to unity and are window-aligned.  The point (x,y)=(0,0) is in the bottom left corner of the window, and (x,y)=(1,1) is in the upper right corner of the window.  The z-coordinate specifies the depth in the
        //! screen-normal direction, with values ranging from -1 to 1.  Smaller z is nearer to the viewer, so an object at z=0.5 would be behind an object at z=0.
        COORDINATES_WINDOW_NORMALIZED = 0,

        //! Coordinates are specified in a 3D Cartesian system (right-handed), where +z is vertical.
        COORDINATES_CARTESIAN = 1
    };

    //! A single bounding box read from a bounding box annotation file
    /**
     * Coordinates follow the YOLO convention: normalized to [0,1] by the image width and height, with the origin at the TOP-LEFT corner of the image and y increasing downward. Note that this is not the
     * convention of Visualizer::COORDINATES_WINDOW_NORMALIZED, whose origin is the bottom-left corner. This is the convention written by RadiationModel::writeImageBoundingBoxes().
     */
    struct BoundingBox {
        //! Integer class identifier of the object enclosed by the box
        uint class_ID = 0;
        //! Center of the box, normalized by the image dimensions, with the origin at the top-left corner of the image
        helios::vec2 center;
        //! Width and height of the box, normalized by the image width and height respectively
        helios::vec2 size;
    };

    //! Read a bounding box annotation file in Ultralytics YOLO format
    /**
     * Every non-blank line must hold exactly five whitespace-separated fields, `class_ID x_center y_center width height`, where the four geometry fields are normalized to [0,1] and are measured from the
     * top-left corner of the image. Blank lines are ignored. Both plain and scientific float notation are accepted. This is the format written by RadiationModel::writeImageBoundingBoxes().
     * \param[in] bbox_file Path to the bounding box annotation file.
     * \return Boxes in the order they appear in the file. Empty if the file contains no boxes.
     */
    [[nodiscard]] static std::vector<BoundingBox> readBoundingBoxFile(const std::string &bbox_file);

    //! Read a file mapping bounding box class IDs to class names
    /**
     * Two line formats are accepted, detected line by line. If the first whitespace-separated token is a non-negative integer and at least one more token follows, the line is read as `class_ID class_name`,
     * which is the format written by RadiationModel::writeImageBoundingBoxes(); the name is the remainder of the line, so names may contain spaces. Otherwise the whole trimmed line is the class name and its
     * class ID is the index of the line among the non-blank lines, counting from zero, which is the standard Ultralytics convention.
     * \param[in] classes_file Path to the class name file.
     * \return Map from class ID to class name.
     * \note A line in the implicit format whose class name begins with a number is indistinguishable from the explicit format and will be read as the explicit format.
     */
    [[nodiscard]] static std::map<uint, std::string> readBoundingBoxClassNames(const std::string &classes_file);

    //! A single segmentation mask read from a COCO JSON annotation file
    /**
     * Each mask holds one or more polygon contours whose vertices are in absolute pixel coordinates measured from the TOP-LEFT corner of the image, with y increasing downward. Note that this differs both
     * from Visualizer::BoundingBox, whose coordinates are normalized to [0,1], and from Visualizer::COORDINATES_WINDOW_NORMALIZED, whose origin is the bottom-left corner. This is the convention written by
     * RadiationModel::writeImageSegmentationMasks().
     */
    struct SegmentationMask {
        //! Integer class identifier of the masked object, taken from the annotation's COCO "category_id"
        uint class_ID = 0;
        //! Name of the class, resolved from the "categories" array of the same file. Empty if the file declares no name for this class ID.
        std::string class_name;
        //! Polygon contours bounding the mask, in absolute pixel coordinates measured from the top-left corner of the image
        std::vector<std::vector<helios::vec2>> polygons;
        //! Width and height in pixels of the image the polygons were authored against, taken from the "images" entry the annotation refers to
        helios::vec2 image_size;
    };

    //! Read a segmentation mask annotation file in COCO JSON format
    /**
     * The file must contain the "images", "annotations" and "categories" arrays of the COCO format. Each annotation contributes one mask, whose polygons come from its "segmentation" field: an array of
     * contours, each a flat list of alternating x and y pixel coordinates. This is the format written by RadiationModel::writeImageSegmentationMasks().
     * \param[in] mask_file Path to the COCO JSON annotation file.
     * \param[in] image_file [optional] Path to the image whose annotations should be read. Only the file name is compared, so a path from a different directory still matches. If this is empty, which is the default, the file must describe exactly one image.
     * \return Masks in the order their annotations appear in the file. Empty if no annotation refers to the selected image.
     * \note Run-length encoded ("counts") segmentations are not supported, because RadiationModel::writeImageSegmentationMasks() never writes them.
     */
    [[nodiscard]] static std::vector<SegmentationMask> readSegmentationMaskFile(const std::string &mask_file, const std::string &image_file = "");

    //! Pseudocolor map tables
    enum Ctable {
        //! "Hot" colormap
        COLORMAP_HOT = 0,
        //! "Cool" colormap
        COLORMAP_COOL = 1,
        //! "Rainbow" colormap
        COLORMAP_RAINBOW = 2,
        //! "Lava" colormap
        COLORMAP_LAVA = 3,
        //! "Parula" colormap
        COLORMAP_PARULA = 4,
        //! "Gray" colormap
        COLORMAP_GRAY = 5,
        //! Custom colormap
        COLORMAP_CUSTOM = 6,
        //! "Lines" colormap with distinct colors
        COLORMAP_LINES = 7,
        //! "Algae" colormap from cmocean (light to dark green)
        COLORMAP_ALGAE = 8,
        //! "Green" colormap (black to green)
        COLORMAP_GREEN = 9
    };

    //! Set camera position
    /**
     * \param[in] cameraPosition (x,y,z) position of the camera, i.e., this is where the actual camera or 'eye' is positioned.
     * \param[in] lookAt (x,y,z) position of where the camera is looking at.
     */
    void setCameraPosition(const helios::vec3 &cameraPosition, const helios::vec3 &lookAt);

    //! Set camera position
    /**
     * \param[in] cameraAngle (elevation,azimuth) angle to the camera with respect to the 'lookAt' position.
     * \param[in] lookAt (x,y,z) position of where the camera is looking at.
     */
    void setCameraPosition(const helios::SphericalCoord &cameraAngle, const helios::vec3 &lookAt);

    //! Set the camera's vertical field of view in degrees. Default value is 45 degrees.
    /**
     * The angle spans the image from its top edge to its bottom edge; the horizontal field of view
     * follows from the framebuffer's aspect ratio. A pinhole camera with a focal length of f pixels
     * and an image H pixels high has a vertical field of view of 2*atan(H/(2f)).
     * \param[in] angle_FOV Vertical angle of the camera field of view in degrees.
     */
    void setCameraFieldOfView(float angle_FOV);

    //! Set the world direction that appears up in the image, fixing the camera's roll
    /**
     * By default the roll is chosen automatically: world +z is up in the image, except for a camera
     * looking within about 2.6 degrees of straight up or down, where world +y is up instead. That
     * rule cannot express every camera, so a camera reproducing a real one sets its up direction
     * here. Only the component perpendicular to the viewing direction matters. It must not be
     * parallel to the viewing direction when the frame is rendered, or rendering raises an error.
     * \param[in] up Direction, in world coordinates, that should point toward the top of the image. Need not be a unit vector.
     * \sa clearCameraUpDirection()
     */
    void setCameraUpDirection(const helios::vec3 &up);

    //! Return to choosing the camera's up direction automatically (the default)
    /** \sa setCameraUpDirection() */
    void clearCameraUpDirection();

    //! Set where the camera's optical axis meets the image, in framebuffer pixels
    /**
     * By default the optical axis passes through the centre of the image. A calibrated camera's
     * principal point is usually a few pixels off centre, and a crop moves it further. The position
     * is given in the pixel coordinates of the images and maps the Visualizer reads back: column from
     * the left edge and row from the top edge, so that (width/2, height/2) is the default. The field
     * of view set by setCameraFieldOfView() keeps its meaning as the angle subtended by the image
     * height; only where the image is centred changes.
     * \param[in] column Horizontal position of the principal point in pixels, from the left edge of the image.
     * \param[in] row Vertical position of the principal point in pixels, from the top edge of the image.
     */
    void setCameraPrincipalPoint(float column, float row);

    //! Set the direction of the light source
    /**
     * \param[in] direction Vector pointing from the scene toward the light source; for example, (0,0,1) places the light directly overhead. It does not need to be a unit vector.
     * \sa getLightDirection(), setLightColor()
     */
    void setLightDirection(const helios::vec3 &direction);

    //! Get the direction of the directional light
    /**
     * \return Unit vector pointing from the scene toward the light source.
     */
    [[nodiscard]] helios::vec3 getLightDirection() const;

    //! Set the color of the directional light
    /**
     * The color tints the light that arrives directly from the directional light, which is the diffuse and specular shading. The ambient light is not affected:
     * its colors are set with \ref setAmbientColors(). Setting the color to black therefore turns the directional light off and leaves the ambient light, which
     * together with \ref addSphereLightSource(), \ref addRectangleLightSource() or \ref addDiskLightSource() gives a scene lit only by lamps.
     *
     * \param[in] color Color of the directional light. The default is a warm white, (1.0, 0.9, 0.8).
     * \note Has no effect unless a lighting model other than \ref LIGHTING_NONE is active.
     * \sa getLightColor(), setLightDirection(), setLightIntensityFactor()
     */
    void setLightColor(const helios::RGBcolor &color);

    //! Get the color of the directional light
    [[nodiscard]] helios::RGBcolor getLightColor() const;

    //! Lighting model to use for shading primitives
    enum LightingModel {
        //! No shading, primitive is colored by its diffuse color
        LIGHTING_NONE = 0,

        //! Phong lighting model is applied to add shading effects to the diffuse color
        LIGHTING_PHONG = 1,

        //! Phong lighting model plus shadowing is applied to add shading effects to the diffuse color
        LIGHTING_PHONG_SHADOWED = 2
    };

    //! Set the lighting model for shading of all primitives
    /**
     * \param[in] lightingmodel Lighting model to be used
     * \sa LightingModel
     */
    void setLightingModel(LightingModel lightingmodel);

    //! Set the light intensity scaling factor
    /**
     * Scales the directional light and the ambient light. It does not scale the sphere, rectangle and disk light sources, whose brightness is set for each
     * one with \ref setLightSourceIntensity().
     * \param[in] lightintensityfactor Scaling factor for light intensity. Default is 1.0
     */
    void setLightIntensityFactor(float lightintensityfactor);

    //! Shape of a light source added to the Visualizer
    enum LightSourceType {
        //! Sphere that emits uniformly in all directions
        LIGHT_SOURCE_SPHERE = 0,

        //! Rectangle that emits from one face
        LIGHT_SOURCE_RECTANGLE = 1,

        //! Disk that emits from one face
        LIGHT_SOURCE_DISK = 2
    };

    //! Add a sphere light source
    /**
     * The sphere emits uniformly from its surface in all directions. Light sources illuminate the scene but are not themselves drawn, and they have an effect
     * only with a lighting model other than \ref LIGHTING_NONE. The light arriving at a surface falls off with distance and with the angle of the surface to
     * the source, and depends on the size of the source: see \ref setLightSourceIntensity() for what the intensity means.
     *
     * At most 25 light sources can exist at a time.
     *
     * \param[in] position (x,y,z) position of the center of the sphere.
     * \param[in] radius Radius of the sphere. Must be positive.
     * \return Identifier of the light source. It stays valid until the source is deleted, and is not reused or changed when other sources are deleted.
     * \sa addRectangleLightSource(), addDiskLightSource(), setLightSourceColor(), setLightSourceIntensity(), deleteLightSource()
     */
    uint addSphereLightSource(const helios::vec3 &position, float radius);

    //! Add a rectangular light source
    /**
     * The rectangle emits from one face only, most strongly along the normal of that face and falling to nothing at grazing angles, like a diffuse panel.
     * Before rotation it lies in the x-y plane and emits upward, toward +z. The conventions are those of RadiationModel::addRectangleRadiationSource().
     *
     * \param[in] position (x,y,z) position of the center of the rectangle.
     * \param[in] size Length of the rectangle along its x-axis (.x) and y-axis (.y) before rotation. Both must be positive.
     * \param[in] rotation_rad Rotation of the rectangle in radians about the x-, y- and then z-axis, each following the right-hand rule. A rotation of (pi,0,0)
     * turns the rectangle to emit downward.
     * \return Identifier of the light source. It stays valid until the source is deleted, and is not reused or changed when other sources are deleted.
     * \sa addSphereLightSource(), addDiskLightSource(), setLightSourceColor(), setLightSourceIntensity(), deleteLightSource()
     */
    uint addRectangleLightSource(const helios::vec3 &position, const helios::vec2 &size, const helios::vec3 &rotation_rad);

    //! Add a disk light source
    /**
     * The disk emits from one face only, most strongly along the normal of that face and falling to nothing at grazing angles. Before rotation it lies in the
     * x-y plane and emits upward, toward +z. The conventions are those of RadiationModel::addDiskRadiationSource().
     *
     * \param[in] position (x,y,z) position of the center of the disk.
     * \param[in] radius Radius of the disk. Must be positive.
     * \param[in] rotation_rad Rotation of the disk in radians about the x-, y- and then z-axis, each following the right-hand rule. A rotation of (pi,0,0)
     * turns the disk to emit downward.
     * \return Identifier of the light source. It stays valid until the source is deleted, and is not reused or changed when other sources are deleted.
     * \sa addSphereLightSource(), addRectangleLightSource(), setLightSourceColor(), setLightSourceIntensity(), deleteLightSource()
     */
    uint addDiskLightSource(const helios::vec3 &position, float radius, const helios::vec3 &rotation_rad);

    //! Delete a light source
    /**
     * The identifiers of the other light sources do not change.
     * \param[in] light_ID Identifier of the light source.
     */
    void deleteLightSource(uint light_ID);

    //! Query whether a light source exists
    /**
     * \param[in] light_ID Identifier of the light source.
     * \return True if a light source with this identifier exists.
     */
    [[nodiscard]] bool doesLightSourceExist(uint light_ID) const;

    //! Get the identifiers of all light sources
    /**
     * \return Identifiers of the sphere, rectangle and disk light sources that exist, in increasing order.
     */
    [[nodiscard]] std::vector<uint> getAllLightSourceIDs() const;

    //! Get the shape of a light source
    /**
     * \param[in] light_ID Identifier of the light source.
     */
    [[nodiscard]] LightSourceType getLightSourceType(uint light_ID) const;

    //! Set the position of a light source
    /**
     * \param[in] light_ID Identifier of the light source.
     * \param[in] position (x,y,z) position of the center of the light source.
     */
    void setLightSourcePosition(uint light_ID, const helios::vec3 &position);

    //! Get the position of the center of a light source
    /**
     * \param[in] light_ID Identifier of the light source.
     */
    [[nodiscard]] helios::vec3 getLightSourcePosition(uint light_ID) const;

    //! Set the rotation of a rectangle or disk light source
    /**
     * \param[in] light_ID Identifier of a rectangle or disk light source. A sphere has no orientation, and giving one is an error.
     * \param[in] rotation_rad Rotation in radians about the x-, y- and then z-axis, replacing the rotation the source had.
     */
    void setLightSourceRotation(uint light_ID, const helios::vec3 &rotation_rad);

    //! Get the rotation of a rectangle or disk light source
    /**
     * \param[in] light_ID Identifier of a rectangle or disk light source.
     * \return Rotation in radians about the x-, y- and then z-axis.
     */
    [[nodiscard]] helios::vec3 getLightSourceRotation(uint light_ID) const;

    //! Set the radius of a sphere or disk light source
    /**
     * \param[in] light_ID Identifier of a sphere or disk light source. The size of a rectangle is set with \ref setLightSourceSize().
     * \param[in] radius Radius of the light source. Must be positive.
     */
    void setLightSourceRadius(uint light_ID, float radius);

    //! Get the radius of a sphere or disk light source
    /**
     * \param[in] light_ID Identifier of a sphere or disk light source.
     */
    [[nodiscard]] float getLightSourceRadius(uint light_ID) const;

    //! Set the size of a rectangular light source
    /**
     * \param[in] light_ID Identifier of a rectangular light source. The size of a sphere or disk is set with \ref setLightSourceRadius().
     * \param[in] size Length of the rectangle along its x-axis (.x) and y-axis (.y) before rotation. Both must be positive.
     */
    void setLightSourceSize(uint light_ID, const helios::vec2 &size);

    //! Get the size of a rectangular light source
    /**
     * \param[in] light_ID Identifier of a rectangular light source.
     * \return Length of the rectangle along its x-axis (.x) and y-axis (.y) before rotation.
     */
    [[nodiscard]] helios::vec2 getLightSourceSize(uint light_ID) const;

    //! Set the color of a light source
    /**
     * \param[in] light_ID Identifier of the light source.
     * \param[in] color Color of the light it emits. The default is white.
     */
    void setLightSourceColor(uint light_ID, const helios::RGBcolor &color);

    //! Get the color of a light source
    /**
     * \param[in] light_ID Identifier of the light source.
     */
    [[nodiscard]] helios::RGBcolor getLightSourceColor(uint light_ID) const;

    //! Set the intensity of a light source
    /**
     * The intensity is the brightness of the surface of the source, as the flux of a radiation model source is the flux leaving its surface. A surface whose
     * whole view is filled by a source of intensity 1 is lit as it is by the directional light shining straight onto it, and a source that fills a fraction
     * of that view lights it by that fraction. Making a source larger at the same intensity therefore makes the scene brighter, and a small source that is
     * to light a scene from a distance needs a large intensity: a sphere of radius R at a distance d fills a fraction (R/d)^2 of the view of a surface that
     * faces it, so it lights that surface as the directional light does when its intensity is (d/R)^2.
     *
     * \param[in] light_ID Identifier of the light source.
     * \param[in] intensity Intensity of the light source. Must not be negative. The default is 1.
     * \note \ref setLightIntensityFactor() does not scale the light sources. \ref setExposure() brightens or darkens the whole image.
     */
    void setLightSourceIntensity(uint light_ID, float intensity);

    //! Get the intensity of a light source
    /**
     * \param[in] light_ID Identifier of the light source.
     */
    [[nodiscard]] float getLightSourceIntensity(uint light_ID) const;

    //! Turn a light source on
    /**
     * A light source is on when it is added. Turning one off with \ref disableLightSource() and on again keeps everything set for it, and its identifier.
     * \param[in] light_ID Identifier of the light source.
     * \sa disableLightSource(), isLightSourceEnabled()
     */
    void enableLightSource(uint light_ID);

    //! Turn a light source off without deleting it
    /**
     * A light source that is off gives no light and costs nothing to draw: it is left out of the shading, and its shadow map is not kept up to date while
     * the geometry changes. Its position, size, color, intensity and identifier are kept, and it still counts toward the number of light sources that can
     * exist. When it is turned on again its shadow map is drawn again only if the geometry or the source changed in the meantime.
     * \param[in] light_ID Identifier of the light source.
     * \sa enableLightSource(), deleteLightSource()
     */
    void disableLightSource(uint light_ID);

    //! Query whether a light source is on
    /**
     * \param[in] light_ID Identifier of the light source.
     * \return True if the light source is on.
     */
    [[nodiscard]] bool isLightSourceEnabled(uint light_ID) const;

    //! Let a light source cast shadows
    /**
     * This is the default. A light source casts shadows only with the \ref LIGHTING_PHONG_SHADOWED lighting model, as the directional light does. Its shadows
     * are drawn from a shadow map of the scene as seen from the center of the source, which is drawn again only when the geometry or the source changes, not
     * when the camera moves.
     * \param[in] light_ID Identifier of the light source.
     * \sa disableLightSourceShadows(), isLightSourceShadowEnabled(), setLightSourceShadowResolution()
     */
    void enableLightSourceShadows(uint light_ID);

    //! Stop a light source from casting shadows
    /**
     * Its light then passes through the geometry, which saves the cost of its shadow map.
     * \param[in] light_ID Identifier of the light source.
     * \sa enableLightSourceShadows()
     */
    void disableLightSourceShadows(uint light_ID);

    //! Query whether a light source casts shadows
    /**
     * \param[in] light_ID Identifier of the light source.
     * \return True if the light source casts shadows when the lighting model is \ref LIGHTING_PHONG_SHADOWED.
     */
    [[nodiscard]] bool isLightSourceShadowEnabled(uint light_ID) const;

    //! Set the resolution of the shadow maps of the light sources
    /**
     * Each light source that casts shadows has a shadow map of six square faces, which together cover every direction from it. A higher resolution gives
     * sharper and more accurate shadows and takes more memory: about 4 bytes for each texel of each face, which is 24 MB for a light source at the default
     * resolution, and 600 MB for 25 of them. The resolution is shared by all light sources; where memory is short, lower it, or turn the shadows of some
     * light sources off with \ref disableLightSourceShadows().
     * \param[in] resolution Side length of each face of a shadow map, in texels. The default is 1024. It must be at least 16 and no more than the largest
     * texture the graphics driver supports.
     * \sa getLightSourceShadowResolution(), enableLightSourceShadows()
     */
    void setLightSourceShadowResolution(uint resolution);

    //! Get the resolution of the shadow maps of the light sources
    /**
     * \return Side length of each face of a shadow map, in texels.
     */
    [[nodiscard]] uint getLightSourceShadowResolution() const;

    //! Render primitive colors exactly as they are set in the Context
    /**
     * By default the fragment shader multiplies vertex-interpolated primitive colors by 1.5, which
     * brightens ordinary renders but means the color read back out of the framebuffer is not the
     * color that was set on the primitive. This mode disables that multiplier so that a color
     * written with \ref helios::Context::setPrimitiveColor() is reproduced exactly in the rendered
     * image, which is required when the framebuffer is used to carry data rather than to be looked
     * at -- for example when object ID codes are encoded as RGB values and decoded from the
     * rendered pixels, as the synthetic annotation plug-in does.
     *
     * Note that exact color reproduction additionally requires that no lighting be applied (see
     * \ref setLightingModel() with \ref LIGHTING_NONE, which is the default) and that the
     * Visualizer be constructed with anti-aliasing disabled, since anti-aliasing blends colors at
     * primitive edges and produces pixel values that decode to meaningless IDs.
     *
     * This mode also disables the linear-light rendering pipeline (see \ref enableLinearPipeline()),
     * because tone mapping and sRGB encoding are non-linear transformations of the color channels
     * and would corrupt any data carried in them.
     *
     * \sa disableExactColorMode()
     */
    void enableExactColorMode();

    //! Restore the default brightening of primitive colors
    /**
     * Also restores the linear-light pipeline, which \ref enableExactColorMode() turns off.
     *
     * \sa enableExactColorMode()
     */
    void disableExactColorMode();

    //! Render using a physically-based linear-light pipeline
    /**
     * This is the default. Albedo is decoded from sRGB to linear light before shading, the shaded
     * radiance is multiplied by the exposure (see \ref setExposure()), passed through an ACES
     * filmic tone curve, and re-encoded to sRGB. Highlights roll off smoothly instead of clipping,
     * and mid-tone gradients are correct.
     *
     * The alternative, selected with \ref disableLinearPipeline(), performs the lighting arithmetic
     * directly on sRGB-encoded color values and writes the result straight to the framebuffer. That
     * is not physically meaningful: sRGB values are non-linear in radiance, so summing an ambient
     * and a diffuse term in that space produces mid-tones that are too dark and shadow terminators
     * that are unnaturally abrupt, and bright surfaces clip hard against the 8-bit framebuffer.
     *
     * This method is therefore only needed to restore the default after \ref
     * disableLinearPipeline() or \ref enableExactColorMode() has turned it off.
     *
     * Text and blended image overlays are authored in display space and are deliberately excluded,
     * as is all 2D screen-space geometry.
     *
     * \note This mode is mutually exclusive with \ref enableExactColorMode(), which needs the
     * framebuffer to read back bit-unchanged. Enabling exact color mode turns this off.
     *
     * \sa disableLinearPipeline(), setExposure()
     */
    void enableLinearPipeline();

    //! Disable the linear-light rendering pipeline
    /**
     * Reverts to performing the lighting arithmetic directly on sRGB-encoded values and writing the
     * result straight to the framebuffer, which is how the Visualizer rendered prior to v1.3.83.
     * Use this to reproduce images generated by earlier versions.
     *
     * \sa enableLinearPipeline()
     */
    void disableLinearPipeline();

    //! Set the exposure applied in linear light before tone mapping
    /**
     * Values greater than 1 brighten the image, values less than 1 darken it. Because the tone
     * curve rolls off smoothly, raising exposure recovers highlight detail rather than clipping it.
     *
     * \param[in] exposure Linear exposure multiplier. Must be positive. Default is 1.0.
     * \note Has no effect if the linear-light pipeline has been turned off (see \ref disableLinearPipeline()).
     */
    void setExposure(float exposure);

    //! Get the exposure applied in linear light before tone mapping
    [[nodiscard]] float getExposure() const;

    //! Query whether the linear-light rendering pipeline is enabled
    [[nodiscard]] bool isLinearPipelineEnabled() const;

    //! Material parameters of the Phong lighting model
    /**
     * The shaded color is `ambient*A*albedo + diffuse*max(0,N.L)*albedo + pi*f_s*max(0,N.L)`, where `A` is the hemispheric
     * ambient term (see \ref Visualizer::setAmbientColors()) and `f_s` is a GGX microfacet specular BRDF: the GGX distribution of
     * roughness `specular_roughness`, the height-correlated Smith masking term, and the exact Fresnel reflectance of a dielectric of
     * refractive index `specular_n`. The highlight is the color of the light, not of the surface.
     *
     * `specular_roughness` and `specular_n` mean the same as the material data of the same names in the radiation plug-in's
     * specular surface layer, and take the same ranges, so a material set up for one is shaded alike by the other.
     *
     * \sa Visualizer::setPhongMaterial()
     */
    struct PhongMaterial {
        //! Ambient reflectance weight, scaling the hemispheric ambient contribution
        float ambient = 1.0f;
        //! Diffuse (Lambertian) reflectance weight
        float diffuse = 0.8f;
        //! GGX roughness (alpha) of the specular highlight, from 0.05 (glossy, small bright highlight) to 1 (broad, faint sheen)
        float specular_roughness = 0.25f;
        //! Refractive index of the surface, from 1 to 3, which sets how much it reflects: 1.5 reflects 4% at normal incidence, rising to 100% at grazing incidence. A value of 1 removes the highlight.
        float specular_n = 1.5f;
    };

    //! Set the material parameters used to shade Context primitives
    /**
     * Controls the weights of the ambient and diffuse lighting terms, and the width and strength of the specular highlight.
     * A Context material can override any of the four parameters for its own primitives with material data (see the Visualizer
     * documentation).
     *
     * The defaults (ambient 1.0, diffuse 0.8, specular_roughness 0.25, specular_n 1.5) give a matte surface with a slight sheen,
     * which suits foliage. Lowering `specular_roughness` gives a glossier, wetter-looking leaf; setting `specular_n` to 1 removes
     * the highlight and recovers a purely Lambertian appearance.
     *
     * \param[in] material Material parameters.
     * \note Has no effect unless a lighting model other than \ref LIGHTING_NONE is active.
     * \note The specular highlight is most useful in combination with \ref enableLinearPipeline(),
     * which lets bright highlights roll off smoothly rather than clipping.
     * \sa getPhongMaterial(), setAmbientColors()
     */
    void setPhongMaterial(const PhongMaterial &material);

    //! Get the Phong material parameters used to shade Context primitives
    [[nodiscard]] PhongMaterial getPhongMaterial() const;

    //! Set the sky and ground colors used by the hemispheric ambient term
    /**
     * Ambient light is approximated as a sky color arriving from above and a ground-bounce color
     * arriving from below, blended according to the vertical component of the surface normal. This
     * gives surfaces facing away from the light soft directional grounding, rather than the flat
     * uniform fill produced by a single constant ambient color.
     *
     * Defaults are a cool sky (0.5, 0.6, 0.75) and a warm ground bounce (0.35, 0.3, 0.22).
     * Setting both to the same value recovers a constant, non-directional ambient term.
     *
     * \param[in] sky_color Ambient color arriving from above.
     * \param[in] ground_color Ambient color arriving from below.
     * \sa getAmbientSkyColor(), getAmbientGroundColor(), setPhongMaterial()
     */
    void setAmbientColors(const helios::RGBcolor &sky_color, const helios::RGBcolor &ground_color);

    //! Get the sky color used by the hemispheric ambient term
    [[nodiscard]] helios::RGBcolor getAmbientSkyColor() const;

    //! Get the ground-bounce color used by the hemispheric ambient term
    [[nodiscard]] helios::RGBcolor getAmbientGroundColor() const;

    //! Shade surfaces using smooth, interpolated per-vertex normals
    /**
     * Each fragment is shaded using a normal interpolated across the primitive from its vertices,
     * rather than the single geometric normal of the face. On a tessellated curved surface this
     * removes the faceted appearance, so that a stem, fruit or trunk reads as smoothly curved
     * rather than as a series of flat panels.
     *
     * This only changes the appearance of geometry that actually supplies distinct vertex normals.
     * Primitives added without them carry the face normal replicated across every vertex, so they
     * shade identically whether smooth shading is enabled or not. Vertex normals are supplied by
     * \ref helios::Context "Context" `Sphere`, `Tube` and `Cone` objects, whose normals are
     * evaluated exactly from the shape's own definition, and by `Polymesh` objects that retain
     * them -- for example a mesh loaded from an OBJ or PLY file carrying vertex normals.
     *
     * Smooth shading is the default. Note that in the OpenGL view, on alpha-masked cutouts such as
     * leaf textures, it can look worse than flat shading, because the interpolated normal no longer
     * agrees with the visible silhouette; \ref disableSmoothShading() is the remedy.
     *
     * The setting applies to the OpenGL view and to path-traced renders (\ref renderPathTraced()), which
     * smooth the same geometry. In path-traced renders it removes the pattern of triangles from the
     * highlights of leaves.
     *
     * \sa disableSmoothShading(), isSmoothShadingEnabled()
     */
    void enableSmoothShading();

    //! Shade surfaces using the flat geometric normal of each face, in the OpenGL view and in path-traced renders
    /**
     * \sa enableSmoothShading()
     */
    void disableSmoothShading();

    //! Query whether smooth shading is enabled
    [[nodiscard]] bool isSmoothShadingEnabled() const;

    //! Draw the depth of the opaque surfaces ahead of the colors when a lighting model is active, which is the default
    /**
     * With \ref LIGHTING_PHONG or \ref LIGHTING_PHONG_SHADOWED, every fragment of every surface is lit, and with shadows or light sources that is most of
     * the cost of a frame. Where surfaces overlap on screen, as the leaves of a canopy do, most of those fragments are hidden by nearer ones. The depth
     * pre-pass draws the scene once more beforehand with no lighting, recording how far the nearest opaque surface is at each pixel, so that the fragments
     * behind it are rejected before they are lit. A scene of many overlapping surfaces is drawn several times faster for it, and a scene with none slightly
     * slower.
     *
     * The image is the same with and without the pre-pass, with one exception. A fragment that is blended with what is behind it (the partly transparent
     * texels at the soft edge of a texture's mask, or a translucent triangle) and that is drawn before a surface behind it has never shown that surface:
     * it showed whatever happened to have been drawn at that pixel earlier, which with the pre-pass is the background where it could before be a surface
     * farther away still.
     *
     * \sa disableDepthPrepass(), isDepthPrepassEnabled()
     */
    void enableDepthPrepass();

    //! Draw each frame in a single pass, lighting every fragment whether or not it ends up visible
    /**
     * \sa enableDepthPrepass()
     */
    void disableDepthPrepass();

    //! Query whether the depth pre-pass is enabled
    [[nodiscard]] bool isDepthPrepassEnabled() const;

    //! Shade surfaces with the normal and bump maps of their Context materials (the default)
    /**
     * A primitive whose material has a normal map (helios::Context::setMaterialNormalMap()) or a bump map (helios::Context::setMaterialBumpMap()) is lit with
     * the shading normal the map gives at each pixel, tilted from the geometric (or, with smooth shading, the interpolated) normal in the tangent frame of the
     * primitive's texture coordinates. Only the lit terms change: the shadow test keeps the geometric normal, and with \ref LIGHTING_NONE the maps have no effect.
     * A terminator term (Chiang et al. 2019, "Taming the Shadow Terminator") fades the direct light smoothly where the shading normal faces the light but the
     * surface does not, so relief does not end in a hard edge on the dark side of a curved surface.
     *
     * Each map is stored once on the GPU at two bytes per texel plus mipmaps, all maps at the size of the largest (at most the maximum texture size), and costs
     * nothing per primitive.
     *
     * \sa disableNormalMaps(), areNormalMapsEnabled()
     */
    void enableNormalMaps();

    //! Ignore normal and bump maps, shading every surface with its geometric (or smooth-shading) normal
    /**
     * The maps stay on the GPU, so they can be turned back on without uploading them again.
     * \sa enableNormalMaps()
     */
    void disableNormalMaps();

    //! Query whether surfaces are shaded with their normal and bump maps
    [[nodiscard]] bool areNormalMapsEnabled() const;

    //! Set the background color for the visualizer window
    /**
     * \param[in] color Background color
     */
    void setBackgroundColor(const helios::RGBcolor &color);

    //! Set the background to be transparent
    /**
     * This method enables transparent background mode. When rendering to the screen (via plotUpdate() or plotInteractive()),
     * a checkerboard pattern is displayed to indicate transparency. When saving to a PNG file (via printWindow() with
     * image_format="png"), the background will have true alpha channel transparency.
     * \note This only affects PNG output. JPEG output will still have an opaque background.
     * \sa setBackgroundColor()
     */
    void setBackgroundTransparent();

    //! Set a custom background image
    /**
     * This method sets a custom texture image as the background. The image will be stretched to fill the window
     * while maintaining the aspect ratio of the window to avoid distortion.
     * \param[in] texture_file Path to the texture image file to use as background
     * \note Supported formats include JPEG and PNG files
     * \sa setBackgroundColor(), setBackgroundTransparent()
     */
    void setBackgroundImage(const char *texture_file);

    //! Set a sky sphere texture as background
    /**
     * \brief Creates a dynamically scaling full sky sphere that keeps the camera always inside using shader-based transformations
     * \param[in] texture_file Path to the spherical/equirectangular texture image file. If nullptr, uses default sky texture (plugins/visualizer/textures/SkyDome_clouds.jpg)
     * \param[in] Ndivisions Number of divisions for sphere tessellation (default: 50)
     * \note This method creates a complete sphere (not just a hemisphere) that surrounds the camera in all directions
     * \note Uses shader transformations to make the sky appear infinitely distant and always contain the camera
     * \note Can be toggled with other background methods (setBackgroundColor, setBackgroundImage, setBackgroundTransparent)
     * \sa setBackgroundColor(), setBackgroundImage(), setBackgroundTransparent()
     */
    void setBackgroundSkyTexture(const char *texture_file = nullptr, uint Ndivisions = 50);

    //! Add a rectangle by giving the coordinates of its center
    /**
     * \param[in] center (x,y,z) location of the rectangle center
     * \param[in] size Size in the x- and y-directions
     * \param[in] rotation spherical rotation angle (elevation,azimuth)
     * \param[in] color R-G-B color of the rectangle
     * \param[in] coordFlag Coordinate system to be used when specifying spatial coordinates. Should be one of "Visualizer::COORDINATES_WINDOW_NORMALIZED" or "Visualizer::COORDINATES_CARTESIAN".
     */
    size_t addRectangleByCenter(const helios::vec3 &center, const helios::vec2 &size, const helios::SphericalCoord &rotation, const helios::RGBcolor &color, CoordinateSystem coordFlag);

    //! Add a rectangle by giving the coordinates of its center
    /**
     * \param[in] center (x,y,z) location of the rectangle center
     * \param[in] size Size in the x- and y-directions
     * \param[in] rotation spherical rotation angle (elevation,azimuth)
     * \param[in] color R-G-B-A color of the rectangle
     * \param[in] coordFlag Coordinate system to be used when specifying spatial coordinates. Should be one of "Visualizer::COORDINATES_WINDOW_NORMALIZED" or "Visualizer::COORDINATES_CARTESIAN".
     */
    size_t addRectangleByCenter(const helios::vec3 &center, const helios::vec2 &size, const helios::SphericalCoord &rotation, const helios::RGBAcolor &color, CoordinateSystem coordFlag);

    //! Add a texture mapped rectangle by giving the coordinates of its center
    /**
     * \param[in] center (x,y,z) location of the rectangle center
     * \param[in] size Size in the x- and y-directions
     * \param[in] rotation spherical rotation angle (elevation,azimuth)
     * \param[in] texture_file File corresponding to the JPEG image to be used as a texture map
     * \param[in] coordFlag Coordinate system to be used when specifying spatial coordinates. Should be one of "Visualizer::COORDINATES_WINDOW_NORMALIZED" or "Visualizer::COORDINATES_CARTESIAN".
     */
    size_t addRectangleByCenter(const helios::vec3 &center, const helios::vec2 &size, const helios::SphericalCoord &rotation, const char *texture_file, CoordinateSystem coordFlag);

    //! Add a rectangle by giving the coordinates of its center - rectangle is colored by and RGB color value but is masked by the alpha channel of a PNG image file
    /**
     * \param[in] center (x,y,z) location of the rectangle center
     * \param[in] size Size in the x- and y-directions
     * \param[in] rotation spherical rotation angle (elevation,azimuth)
     * \param[in] color R-G-B color of the rectangle
     * \param[in] texture_file File corresponding to the JPEG image to be used as a texture map
     * \param[in] coordFlag Coordinate system to be used when specifying spatial coordinates. Should be one of "Visualizer::COORDINATES_WINDOW_NORMALIZED" or "Visualizer::COORDINATES_CARTESIAN".
     */
    size_t addRectangleByCenter(const helios::vec3 &center, const helios::vec2 &size, const helios::SphericalCoord &rotation, const helios::RGBcolor &color, const char *texture_file, CoordinateSystem coordFlag);

    //! Add a texture masked rectangle by giving the coordinates of its center
    /**
     * \param[in] center (x,y,z) location of the rectangle center
     * \param[in] size Size in the x- and y-directions
     * \param[in] rotation spherical rotation angle (elevation,azimuth)
     * \param[in] color R-G-B color of the rectangle
     * \param[in] glyph Pixel map of true/false values for a transparency mask
     * \param[in] coordFlag Coordinate system to be used when specifying spatial coordinates. Should be one of "Visualizer::COORDINATES_WINDOW_NORMALIZED" or "Visualizer::COORDINATES_CARTESIAN".
     */
    size_t addRectangleByCenter(const helios::vec3 &center, const helios::vec2 &size, const helios::SphericalCoord &rotation, const helios::RGBcolor &color, const Glyph *glyph, CoordinateSystem coordFlag);

    //! Add a rectangle by giving the coordinates of its four vertices
    /**
     * \param[in] vertices (x,y,z) coordinates of four vertices
     * \param[in] color R-G-B color of the rectangle
     * \param[in] coordFlag Coordinate system to be used when specifying spatial coordinates. Should be one of "Visualizer::COORDINATES_WINDOW_NORMALIZED" or "Visualizer::COORDINATES_CARTESIAN".
     */
    size_t addRectangleByVertices(const std::vector<helios::vec3> &vertices, const helios::RGBcolor &color, CoordinateSystem coordFlag);

    //! Add a rectangle by giving the coordinates of its four vertices
    /**
     * \param[in] vertices (x,y,z) coordinates of four vertices
     * \param[in] color R-G-B-A color of the rectangle
     * \param[in] coordFlag Coordinate system to be used when specifying spatial coordinates. Should be one of "Visualizer::COORDINATES_WINDOW_NORMALIZED" or "Visualizer::COORDINATES_CARTESIAN".
     */
    size_t addRectangleByVertices(const std::vector<helios::vec3> &vertices, const helios::RGBAcolor &color, CoordinateSystem coordFlag);

    //! Add a rectangle by giving the coordinates of its four vertices
    /**
     * \param[in] vertices (x,y,z) coordinates of four vertices
     * \param[in] texture_file File corresponding to the JPEG image to be used as a texture map
     * \param[in] coordFlag Coordinate system to be used when specifying spatial coordinates. Should be one of "Visualizer::COORDINATES_WINDOW_NORMALIZED" or "Visualizer::COORDINATES_CARTESIAN".
     */
    size_t addRectangleByVertices(const std::vector<helios::vec3> &vertices, const char *texture_file, CoordinateSystem coordFlag);

    //! Add a rectangle by giving the coordinates of its four vertices and color by texture map
    /**
     * \param[in] vertices (x,y,z) coordinates of four vertices
     * \param[in] texture_file File corresponding to the JPEG image to be used as a texture map
     * \param[in] uvs u-v coordinates for rectangle vertices
     * \param[in] coordFlag Coordinate system to be used when specifying spatial coordinates. Should be one of "Visualizer::COORDINATES_WINDOW_NORMALIZED" or "Visualizer::COORDINATES_CARTESIAN".
     */
    size_t addRectangleByVertices(const std::vector<helios::vec3> &vertices, const char *texture_file, const std::vector<helios::vec2> &uvs, CoordinateSystem coordFlag);

    //! Add a rectangle by giving the coordinates of its four vertices and mask by texture map transparency channel, but color by R-G-B value
    /**
     * \param[in] vertices (x,y,z) coordinates of four vertices
     * \param[in] texture_file File corresponding to the JPEG image to be used as a texture map
     * \param[in] uvs u-v coordinates for rectangle vertices
     * \param[in] color R-G-B color of the rectangle
     * \param[in] coordFlag Coordinate system to be used when specifying spatial coordinates. Should be one of "Visualizer::COORDINATES_WINDOW_NORMALIZED" or "Visualizer::COORDINATES_CARTESIAN".
     */
    size_t addRectangleByVertices(const std::vector<helios::vec3> &vertices, const helios::RGBcolor &color, const char *texture_file, const std::vector<helios::vec2> &uvs, CoordinateSystem coordFlag);

    //! Add a rectangle by giving the coordinates of its four vertices - rectangle is colored by an RGB color value but is masked by the alpha channel of a PNG image file
    /**
     * \param[in] vertices (x,y,z) coordinates of four vertices
     * \param[in] color R-G-B color of the rectangle
     * \param[in] texture_file File corresponding to the JPEG image to be used as a texture map
     * \param[in] coordFlag Coordinate system to be used when specifying spatial coordinates. Should be one of "Visualizer::COORDINATES_WINDOW_NORMALIZED" or "Visualizer::COORDINATES_CARTESIAN".
     */
    size_t addRectangleByVertices(const std::vector<helios::vec3> &vertices, const helios::RGBcolor &color, const char *texture_file, CoordinateSystem coordFlag);

    //! Add a rectangle by giving the coordinates of its four vertices
    /**
     * \param[in] vertices (x,y,z) coordinates of four vertices
     * \param[in] color R-G-B color of the glyph
     * \param[in] glyph Glyph object used to render rectangle
     * \param[in] coordFlag Coordinate system to be used when specifying spatial coordinates. Should be one of "Visualizer::COORDINATES_WINDOW_NORMALIZED" or "Visualizer::COORDINATES_CARTESIAN".
     */
    size_t addRectangleByVertices(const std::vector<helios::vec3> &vertices, const helios::RGBcolor &color, const Glyph *glyph, CoordinateSystem coordFlag);

    //! Add a rectangle by giving the coordinates of its four vertices
    /**
     * \param[in] vertices (x,y,z) coordinates of four vertices
     * \param[in] color R-G-B-A color of the glyph
     * \param[in] glyph Glyph object used to render rectangle
     * \param[in] coordFlag Coordinate system to be used when specifying spatial coordinates. Should be one of "Visualizer::COORDINATES_WINDOW_NORMALIZED" or "Visualizer::COORDINATES_CARTESIAN".
     */
    size_t addRectangleByVertices(const std::vector<helios::vec3> &vertices, const helios::RGBAcolor &color, const Glyph *glyph, CoordinateSystem coordFlag);

    //! Add a triangle by giving the coordinates of its three vertices
    /**
     * \param[in] vertex0 (x,y,z) location of first vertex
     * \param[in] vertex1 (x,y,z) location of first vertex
     * \param[in] vertex2 (x,y,z) location of first vertex
     * \param[in] color R-G-B color of the triangle
     * \param[in] coordFlag Coordinate system to be used when specifying spatial coordinates. Should be one of "Visualizer::COORDINATES_WINDOW_NORMALIZED" or "Visualizer::COORDINATES_CARTESIAN".
     */
    size_t addTriangle(const helios::vec3 &vertex0, const helios::vec3 &vertex1, const helios::vec3 &vertex2, const helios::RGBcolor &color, CoordinateSystem coordFlag);

    //! Add a triangle by giving the coordinates of its three vertices
    /**
     * \param[in] vertex0 (x,y,z) location of first vertex
     * \param[in] vertex1 (x,y,z) location of first vertex
     * \param[in] vertex2 (x,y,z) location of first vertex
     * \param[in] color R-G-B-A color of the triangle
     * \param[in] coordFlag Coordinate system to be used when specifying spatial coordinates. Should be one of "Visualizer::COORDINATES_WINDOW_NORMALIZED" or "Visualizer::COORDINATES_CARTESIAN".
     */
    size_t addTriangle(const helios::vec3 &vertex0, const helios::vec3 &vertex1, const helios::vec3 &vertex2, const helios::RGBAcolor &color, CoordinateSystem coordFlag);

    //! Add a triangle by giving the coordinates of its three vertices and color by texture map
    /**
     * \param[in] vertex0 (x,y,z) location of first vertex
     * \param[in] vertex1 (x,y,z) location of first vertex
     * \param[in] vertex2 (x,y,z) location of first vertex
     * \param[in] texture_file File corresponding to the image to be used as a texture map
     * \param[in] uv0 u-v texture coordinates of vertex0
     * \param[in] uv1 u-v texture coordinates of vertex1
     * \param[in] uv2 u-v texture coordinates of vertex2
     * \param[in] coordFlag Coordinate system to be used when specifying spatial coordinates. Should be one of "Visualizer::COORDINATES_WINDOW_NORMALIZED" or "Visualizer::COORDINATES_CARTESIAN".
     */
    size_t addTriangle(const helios::vec3 &vertex0, const helios::vec3 &vertex1, const helios::vec3 &vertex2, const char *texture_file, const helios::vec2 &uv0, const helios::vec2 &uv1, const helios::vec2 &uv2, CoordinateSystem coordFlag);

    //! Add a triangle by giving the coordinates of its three vertices and color by a constant color, but mask using transparency channel of texture map
    /**
     * \param[in] vertex0 (x,y,z) location of first vertex
     * \param[in] vertex1 (x,y,z) location of first vertex
     * \param[in] vertex2 (x,y,z) location of first vertex
     * \param[in] texture_file File corresponding to the image to be used as a texture map
     * \param[in] uv0 u-v texture coordinates of vertex0
     * \param[in] uv1 u-v texture coordinates of vertex1
     * \param[in] uv2 u-v texture coordinates of vertex2
     * \param[in] color R-G-B-A color of the triangle
     * \param[in] coordFlag Coordinate system to be used when specifying spatial coordinates. Should be one of "Visualizer::COORDINATES_WINDOW_NORMALIZED" or "Visualizer::COORDINATES_CARTESIAN".
     */
    size_t addTriangle(const helios::vec3 &vertex0, const helios::vec3 &vertex1, const helios::vec3 &vertex2, const char *texture_file, const helios::vec2 &uv0, const helios::vec2 &uv1, const helios::vec2 &uv2, const helios::RGBAcolor &color,
                       CoordinateSystem coordFlag);

    //! Add a voxel by giving the coordinates of its center
    /**
     * \param[in] center (x,y,z) location of the voxel center
     * \param[in] size Size in the x-, y- and z-directions
     * \param[in] rotation Spherical rotation angle (elevation,azimuth)
     * \param[in] color R-G-B color of the voxel
     * \param[in] coordFlag Coordinate system to be used when specifying spatial coordinates. Should be one of "Visualizer::COORDINATES_WINDOW_NORMALIZED" or "Visualizer::COORDINATES_CARTESIAN".
     */
    std::vector<size_t> addVoxelByCenter(const helios::vec3 &center, const helios::vec3 &size, const helios::SphericalCoord &rotation, const helios::RGBcolor &color, CoordinateSystem coordFlag);

    //! Add a voxel by giving the coordinates of its center
    /**
     * \param[in] center (x,y,z) location of the voxel center
     * \param[in] size Size in the x-, y- and z-directions
     * \param[in] rotation Spherical rotation angle (elevation,azimuth)
     * \param[in] color R-G-B-A color of the voxel
     * \param[in] coordFlag Coordinate system to be used when specifying spatial coordinates. Should be one of "Visualizer::COORDINATES_WINDOW_NORMALIZED" or "Visualizer::COORDINATES_CARTESIAN".
     */
    std::vector<size_t> addVoxelByCenter(const helios::vec3 &center, const helios::vec3 &size, const helios::SphericalCoord &rotation, const helios::RGBAcolor &color, CoordinateSystem coordFlag);

    //! Add Lines by giving the coordinates of points along the Lines
    /**
     * \param[in] start (x,y,z) coordinates of line starting position
     * \param[in] end (x,y,z) coordinates of line ending position
     * \param[in] color R-G-B color of the line
     * \param[in] coordinate_system Coordinate system to be used when specifying spatial coordinates. Should be one of "Visualizer::COORDINATES_WINDOW_NORMALIZED" or "Visualizer::COORDINATES_CARTESIAN".
     */
    size_t addLine(const helios::vec3 &start, const helios::vec3 &end, const helios::RGBcolor &color, CoordinateSystem coordinate_system);

    //! Add Lines by giving the coordinates of points along the Lines
    /**
     * \param[in] start (x,y,z) coordinates of line starting position
     * \param[in] end (x,y,z) coordinates of line ending position
     * \param[in] color R-G-B-A color of the line
     * \param[in] coordFlag Coordinate system to be used when specifying spatial coordinates. Should be one of "Visualizer::COORDINATES_WINDOW_NORMALIZED" or "Visualizer::COORDINATES_CARTESIAN".
     */
    size_t addLine(const helios::vec3 &start, const helios::vec3 &end, const helios::RGBAcolor &color, CoordinateSystem coordFlag);

    //! Add Lines by giving the coordinates of points along the Lines with custom line width
    /**
     * \param[in] start (x,y,z) coordinates of line starting position
     * \param[in] end (x,y,z) coordinates of line ending position
     * \param[in] color R-G-B color of the line
     * \param[in] line_width Width of the line in pixels (rendered using geometry shaders for cross-platform wide line support)
     * \param[in] coordinate_system Coordinate system to be used when specifying spatial coordinates. Should be one of "Visualizer::COORDINATES_WINDOW_NORMALIZED" or "Visualizer::COORDINATES_CARTESIAN".
     * \note Line widths are rendered using geometry shaders which expand line primitives into screen-aligned quads, providing consistent wide line rendering across all platforms including macOS.
     */
    size_t addLine(const helios::vec3 &start, const helios::vec3 &end, const helios::RGBcolor &color, float line_width, CoordinateSystem coordinate_system);

    //! Add Lines by giving the coordinates of points along the Lines with custom line width
    /**
     * \param[in] start (x,y,z) coordinates of line starting position
     * \param[in] end (x,y,z) coordinates of line ending position
     * \param[in] color R-G-B-A color of the line
     * \param[in] line_width Width of the line in pixels (rendered using geometry shaders for cross-platform wide line support)
     * \param[in] coordFlag Coordinate system to be used when specifying spatial coordinates. Should be one of "Visualizer::COORDINATES_WINDOW_NORMALIZED" or "Visualizer::COORDINATES_CARTESIAN".
     * \note Line widths are rendered using geometry shaders which expand line primitives into screen-aligned quads, providing consistent wide line rendering across all platforms including macOS.
     */
    size_t addLine(const helios::vec3 &start, const helios::vec3 &end, const helios::RGBAcolor &color, float line_width, CoordinateSystem coordFlag);

    //! Add a point by giving its coordinates and size
    /**
     * \param[in] position (x,y,z) coordinates of Point
     * \param[in] color R-G-B color of the Point
     * \param[in] pointsize Size of the point in font points
     * \param[in] coordinate_system Coordinate system to be used when specifying spatial coordinates. Should be one of "Visualizer::COORDINATES_WINDOW_NORMALIZED" or "Visualizer::COORDINATES_CARTESIAN".
     */
    size_t addPoint(const helios::vec3 &position, const helios::RGBcolor &color, float pointsize, CoordinateSystem coordinate_system);

    //! Add a point by giving its coordinates and size
    /**
     * \param[in] position (x,y,z) coordinates of Point
     * \param[in] color R-G-B-A color of the Point
     * \param[in] pointsize Size of the point in font points
     * \param[in] coordinate_system Coordinate system to be used when specifying spatial coordinates. Should be one of "Visualizer::COORDINATES_WINDOW_NORMALIZED" or "Visualizer::COORDINATES_CARTESIAN".
     */
    size_t addPoint(const helios::vec3 &position, const helios::RGBAcolor &color, float pointsize, CoordinateSystem coordinate_system);

    //! Add a sphere by giving the radius and center
    /**
     * \param[in] radius Radius of the sphere
     * \param[in] center (x,y,z) location of sphere center
     * \param[in] Ndivisions Number of discrete divisions in making sphere
     * \param[in] color R-G-B color of the sphere
     * \param[in] coordinate_system Coordinate system to be used when specifying spatial coordinates. Should be one of "Visualizer::COORDINATES_WINDOW_NORMALIZED" or "Visualizer::COORDINATES_CARTESIAN".
     */
    std::vector<size_t> addSphereByCenter(float radius, const helios::vec3 &center, uint Ndivisions, const helios::RGBcolor &color, CoordinateSystem coordinate_system);

    //! Add a sphere by giving the radius and center
    /**
     * \param[in] radius Radius of the sphere
     * \param[in] center (x,y,z) location of sphere center
     * \param[in] Ndivisions Number of discrete divisions in making sphere
     * \param[in] color R-G-B-A color of the sphere
     * \param[in] coordinate_system Coordinate system to be used when specifying spatial coordinates. Should be one of "Visualizer::COORDINATES_WINDOW_NORMALIZED" or "Visualizer::COORDINATES_CARTESIAN".
     */
    std::vector<size_t> addSphereByCenter(float radius, const helios::vec3 &center, uint Ndivisions, const helios::RGBAcolor &color, CoordinateSystem coordinate_system);

    //! Add a Sky Dome, which is a hemispherical dome colored by a sky texture map
    /**
     * \deprecated This method is deprecated and will be removed in a future version. Use setBackgroundSkyTexture() instead, which provides a more robust sky rendering solution that dynamically scales with camera movement.
     * \param[in] radius Radius of the dome
     * \param[in] center (x,y,z) location of dome center
     * \param[in] Ndivisions Number of discrete divisions in making hemisphere
     * \param[in] texture_file Name of the texture map file
     * \sa setBackgroundSkyTexture()
     */
    [[deprecated]]
    std::vector<size_t> addSkyDomeByCenter(float radius, const helios::vec3 &center, uint Ndivisions, const char *texture_file);

    //! Add a Sky Dome, which is a hemispherical dome colored by a sky texture map
    /** \note This function has been deprecated, as layers are no longer supported. */
    [[deprecated]]
    void addSkyDomeByCenter(float radius, const helios::vec3 &center, uint Ndivisions, const char *texture_file, int layer);

    //! Add a text box by giving the coordinates of its center
    /**
     * \param[in] textstring String of text to display
     * \param[in] center (x,y,z) location of the text box center
     * \param[in] rotation Spherical rotation angle in radians (elevation,azimuth)
     * \param[in] fontcolor Color of the font
     * \param[in] fontsize Size of the text font in points
     * \param[in] coordinate_system Coordinate system to be used when specifying spatial coordinates. Should be one of "Visualizer::COORDINATES_WINDOW_NORMALIZED" or "Visualizer::COORDINATES_CARTESIAN".
     */
    std::vector<size_t> addTextboxByCenter(const char *textstring, const helios::vec3 &center, const helios::SphericalCoord &rotation, const helios::RGBcolor &fontcolor, uint fontsize, const char *fontname, CoordinateSystem coordinate_system);

    //! Measure the rendered size of a text string without adding it to the visualizer
    /**
     * Returns the extent that \ref addTextboxByCenter() would occupy for the same string, font and font size, in window-normalized units. The width is the sum of the glyph advances, so it includes the side
     * bearings; the height is that of the tallest glyph in the string, so it depends on which characters the string contains. The '_' and '^' subscript and superscript markers are handled exactly as
     * \ref addTextboxByCenter() handles them: they occupy no width themselves and halve the size of the character that follows.
     * \param[in] textstring Text to be measured.
     * \param[in] fontsize Size of the text font in points.
     * \param[in] fontname Name of a font in the plugins/visualizer/fonts directory, for example "OpenSans-Regular".
     * \return Width and height of the text in window-normalized units.
     * \note The result depends on the current framebuffer dimensions and DPI scale, and therefore changes when the window is resized.
     */
    [[nodiscard]] helios::vec2 getTextboxSize(const char *textstring, uint fontsize, const char *fontname) const;

    //! Removes the geometry with the specified ID from the visualizer.
    /**
     * \param[in] geometry_id The unique identifier of the geometry to delete.
     */
    void deleteGeometry(size_t geometry_id);

    //! Get the vertices of a geometry primitive
    /**
     * \param[in] geometry_id The unique identifier of the geometry
     * \return Vector of vertices in the same coordinate system they were added with
     * \note For COORDINATES_WINDOW_NORMALIZED, returns vertices in [0,1] range. For COORDINATES_CARTESIAN, returns vertices in world coordinates.
     */
    [[nodiscard]] std::vector<helios::vec3> getGeometryVertices(size_t geometry_id) const;

    //! Set the vertices of a geometry primitive
    /**
     * \param[in] geometry_id The unique identifier of the geometry
     * \param[in] vertices New vertex positions in the same coordinate system the geometry was created with
     * \note For COORDINATES_WINDOW_NORMALIZED, provide vertices in [0,1] range. For COORDINATES_CARTESIAN, provide vertices in world coordinates.
     */
    void setGeometryVertices(size_t geometry_id, const std::vector<helios::vec3> &vertices);

    //! Add a coordinate axis with at the origin with unit length
    void addCoordinateAxes();

    //! Add a coordinate axis
    /**
     * \param[in] origin (x,y,z) location of the coordinate axes orign
     * \param[in] length length of coordinate axis lines from origin in each direction
     * \param[in] sign either "both" or "positive" should the axes be drawn in both positive and negative directions or just positive
     */
    void addCoordinateAxes(const helios::vec3 &origin, const helios::vec3 &length, const std::string &sign);

    //! Remove coordinate axes (if created with Visualizer::addCoordinateAxes)
    void disableCoordinateAxes();

    //! Add a coordinate axis
    /**
     * \param[in] center (x,y,z) location of the center of the grid
     * \param[in] size size of the grid in each direction
     * \param[in] subdiv number of grid subdivisions in each direction
     */
    void addGridWireFrame(const helios::vec3 &center, const helios::vec3 &size, const helios::int3 &subdiv);

    //! Enable the colorbar
    void enableColorbar();

    //! Disable the colorbar
    void disableColorbar();

    //! Set the position of the colorbar in normalized window coordinates (0-1)
    /**
     * \param[in] position Position of the colorbar in normalized window coordinates
     */
    void setColorbarPosition(helios::vec3 position);

    //! Set the size of the colorbar in normalized window units (0-1)
    /**
     * \param[in] size Size of the colorbar in normalized window units (0-1)
     */
    void setColorbarSize(helios::vec2 size);

    //! Set the range of the Colorbar
    /**
     * \param[in] cmin Minimum value
     * \param[in] cmax Maximum value
     * \note The command is ignored if cmin is greater than cmax.
     */
    void setColorbarRange(float cmin, float cmax);

    //! Set the values in the colorbar where ticks and labels should be placed
    /**
     * \param[in] ticks Vector of values corresponding to ticks
        \note If tick values are outside of the colorbar range (see setColorbarRange()), the colorbar range will be automatically expanded to fit the tick values, and a warning is issued if messages are enabled. Because the colormap limits follow the colorbar range, this changes the colors shown as well as the labels. To keep an explicit range authoritative, call setColorbarRange() after setColorbarTicks().
    */
    void setColorbarTicks(const std::vector<float> &ticks);

    //! Set the title of the Colorbar
    /**
     * \param[in] title Colorbar title
     */
    void setColorbarTitle(const char *title);

    //! Set the RGB color of the colorbar text
    /**
     * \param[in] color Font color
     */
    void setColorbarFontColor(helios::RGBcolor color);

    //! Set the font size of the colorbar text
    /**
     * \param[in] font_size Font size
     */
    void setColorbarFontSize(uint font_size);

    //! Set the colormap used in Colorbar/visualization based on pre-defined colormaps
    /**
     * \param[in] colormap_name Name of a colormap.
     * \note Valid colormaps are "COLORMAP_HOT", "COLORMAP_COOL", "COLORMAP_LAVA", "COLORMAP_RAINBOW", "COLORMAP_PARULA", "COLORMAP_GRAY", "COLORMAP_LINES", "COLORMAP_ALGAE", "COLORMAP_GREEN". The colormaps are defined by \ref helios::Context::getColormapControlPoints(), and so are identical to those of \ref helios::Context::colorPrimitiveByDataPseudocolor().
     */
    void setColormap(Ctable colormap_name);

    //! Set the colormap used in Colorbar/visualization based on a custom colormap
    /**
     * \param[in] colors Vector of colors defining control points on the colormap.
     * \param[in] divisions Vector of values defining the normalized coordinates of each color control point on the colormap.
     */
    void setColormap(const std::vector<helios::RGBcolor> &colors, const std::vector<float> &divisions);

    //! Get the current colormap used in Colorbar/visualization
    [[nodiscard]] Colormap getCurrentColormap() const;

    //! Add all geometry from the Context to the visualizer
    /**
     * \param[in] context_ptr Pointer to the simulation context
     */
    void buildContextGeometry(helios::Context *context_ptr);

    //! Add select geometry from the Context to the visualizer by their UUIDs
    /**
     * \param[in] context_ptr Pointer to the simulation context
     * \param[in] UUIDs UUIDs of Context primitives to be added to the visualizer
     */
    void buildContextGeometry(helios::Context *context_ptr, const std::vector<uint> &UUIDs);

    //! Recolors the displayed Context geometry with the current colormap, colorbar range and color source.
    /**
     * When the colorbar range was not set by the user it is first recomputed from the displayed data-colored primitives.
     * Geometry added directly to the Visualizer is left alone, and without a Context there is nothing to recolor.
     */
    void updateContextPrimitiveColors();

    //! Color primitives from Context by color mapping their 'Primitive Data'
    /**
     * \param[in] data_name Name of 'Primitive Data'
     * \note If the data value does not exist for a certain primitive, a value of 0 is assumed.
     */
    void colorContextPrimitivesByData(const char *data_name);

    //! Color primitives from Context by color mapping their 'Primitive Data'
    /**
     * \param[in] data_name Name of 'Primitive Data'
     * \param[in] UUIDs UUID's of primitives to be colored by data
     * \note If the data value does not exist for a certain primitive, a value of 0 is assumed.
     */
    void colorContextPrimitivesByData(const char *data_name, const std::vector<uint> &UUIDs);

    //! Color primitives from Context by color mapping their 'Object Data'
    /**
     * \param[in] data_name Name of 'Object Data'
     * \note If the data value does not exist for a certain primitive, a value of 0 is assumed.
     */
    void colorContextPrimitivesByObjectData(const char *data_name);

    //! Color primitives from Context by color mapping their 'Object Data'
    /**
     * \param[in] data_name Name of 'Object Data'
     * \param[in] ObjIDs Object ID's of primitives to be colored by object data
     * \note If the data value does not exist for a certain primitive, a value of 0 is assumed.
     */
    void colorContextPrimitivesByObjectData(const char *data_name, const std::vector<uint> &ObjIDs);

    //! Color primitives from Context with a random color
    /**
     * \param[in] UUIDs Primitive UUIDs to color randomly
     * \note Useful for visualizing individual primitives that are part of compound objects
     */
    void colorContextPrimitivesRandomly(const std::vector<uint> &UUIDs);

    //! Color primitives from Context with a random color
    /**
     * \note Useful for visualizing individual primitives that are part of compound objects
     */
    void colorContextPrimitivesRandomly();

    //! Color objects from Context with a random color
    /**
     * \note Useful for visualizing individual objects
     */
    void colorContextObjectsRandomly(const std::vector<uint> &ObjIDs);

    //! Color objects from Context with a random color
    /**
     * \note Useful for visualizing individual objects
     */
    void colorContextObjectsRandomly();

    //! Make Helios logo watermark invisible
    void hideWatermark();

    //! Make Helios logo watermark visible
    void showWatermark();

    //! Update watermark geometry to match current window size
    void updateWatermark();

    //! Make navigation gizmo (coordinate axes indicator) invisible
    void hideNavigationGizmo();

    //! Make navigation gizmo (coordinate axes indicator) visible
    void showNavigationGizmo();

    //! Handle mouse click for navigation gizmo interaction
    /**
     * \param[in] screen_x Mouse x-coordinate in screen space
     * \param[in] screen_y Mouse y-coordinate in screen space
     */
    void handleGizmoClick(double screen_x, double screen_y);

    //! Handle mouse hover for navigation gizmo interaction
    /**
     * \param[in] screen_x Mouse x-coordinate in screen space
     * \param[in] screen_y Mouse y-coordinate in screen space
     */
    void handleGizmoHover(double screen_x, double screen_y);

    //! Plot current geometry into an interactive graphics window
    std::vector<helios::vec3> plotInteractive();

    //! Run one rendering loop from plotInteractive()
    /**
     * This is the body of plotInteractive()'s render loop, exposed so that an external loop can
     * drive rendering itself. Any geometry pending upload is transferred to the GPU before
     * rendering, but unlike plotUpdate() the Context geometry is not rebuilt: call
     * buildContextGeometry() or plotUpdate() if primitives have been added to or changed in the
     * Context since the last render.
     * \param[in] getKeystrokes If false, do not update visualization with input keystrokes.
     */
    void plotOnce(bool getKeystrokes);

    //! Plot the depth map (distance from camera to nearest object)
    /**
     * The resulting image is normalized depth, where white = closest and black = farthest.
     */
    void plotDepthMap();

    //! Update the graphics window based on current geometry, then continue the program
    void plotUpdate();

    //! Update the graphics window based on current geometry, then continue the program, with the option not to display the graphic window
    /** If running a large number of renderings, or running remotely, it can be desirable to not open the graphic window.
     * \param[in] hide_window If false, do not display the graphic window.
     */
    void plotUpdate(bool hide_window);

    //! Do the part of plotUpdate() that brings the Context geometry into the visualizer, which needs no OpenGL
    /**
     * The next plotUpdate() then skips this work, unless the Context geometry has changed in the meantime. This lets the work be done on another thread: rendering several visualizers one after another is then limited by the time to draw, rather than
     * by the time to update each one in turn. Only the call to plotUpdate() needs the thread with the OpenGL contexts.
     *
     * This may be called at the same time for different visualizers only when each has a different Context. Nothing else may be done with the visualizer or its Context on other threads during the call.
     *
     * A change made after this call to the data of a material, or to which primitives are colored by data, may not appear until the plotUpdate() after next, so this should be called just before plotUpdate().
     */
    void prepareContextGeometry();

    //! Make this visualizer's OpenGL context the current one
    /**
     * Each visualizer has its own OpenGL context, so several can be alive together, such as one per simulated environment. Drawing, reading images, and destruction do this themselves. Call it before any other method that
     * touches the GPU, such as adding a texture, if another visualizer has been used since this one was.
     */
    void makeContextCurrent() const;

    //! Print the current graphics window to a JPEG image file. File will be given a default filename and saved to the current directory from which the executable was run.
    /**
     * \sa printWindow(const char*, const std::string&) for how the frame being captured is produced.
     */
    void printWindow();

    //! Print the current graphics window to an image file
    /**
     * The frame is rendered as part of the capture, so it is not necessary to call \ref plotUpdate()
     * beforehand: handing the Visualizer a Context with \ref buildContextGeometry() and calling this
     * straight away produces a correct image. A render is performed whenever the frame currently on
     * the GPU is not the one that would be captured - because geometry changed, the camera moved, or
     * the navigation gizmo had to be hidden for the capture - and is skipped when it would produce an
     * identical frame. Calling \ref plotUpdate() first is therefore harmless but redundant.
     *
     * The navigation gizmo is always absent from the captured image, and is restored afterwards if it
     * was enabled.
     *
     * \param[in] outfile Path to file where image should be saved.
     * \param[in] image_format Format of the output image: "jpeg" (default) or "png".
     * \note If using PNG format with transparent background mode (setBackgroundTransparent()), the output will have alpha channel transparency.
     * \note If outfile does not have an appropriate extension, it will be appended based on image_format.
     */
    void printWindow(const char *outfile, const std::string &image_format = "jpeg");

    //! How a path-traced PNG or JPEG image turns radiance into displayed colors
    enum class PathTraceViewTransform {
        //! Exposure, then clip to 1 and sRGB-encode. Colors below 1 are reproduced exactly, which suits colormaps; brighter ones clip.
        STANDARD,
        //! A close approximation of Blender's default "AgX" view: highlights roll off toward white over about 6.5 stops above middle grey, and very bright saturated colors desaturate, so skies and sunlit surfaces do not clip
        AGX
    };

    //! How the samples of a path-traced pixel are spread over the image
    enum class PathTracePixelFilter {
        //! Uniformly over the pixel
        BOX,
        //! Over the pixel and its neighbours with Blackman-Harris weights, as Cycles' default filter: a little softer and free of the jagged edges a box filter can leave
        BLACKMAN_HARRIS
    };

    //! Device a path-traced render runs on
    enum class PathTraceDevice {
        //! A GPU when a usable one is found (through Vulkan), otherwise the CPU, saying why when messages are enabled
        AUTO,
        //! The CPU, on all its cores
        CPU,
        //! A GPU, through Vulkan compute (an error is raised, giving the reason, if no usable Vulkan GPU is found)
        VULKAN
    };

    //! Settings of a path-traced render, for renderPathTraced
    struct PathTraceSettings {
        //! Number of light paths traced through each pixel. More samples give less noise; the noise falls as one over the square root of the number.
        uint samples_per_pixel = 64;
        //! Number of times a light path may be reflected or transmitted after the first surface it meets. 0 gives direct lighting only.
        uint max_bounces = 8;
        //! Exposure in stops applied to the radiance before the view transform of a PNG or JPEG image, each stop doubling the brightness. It is not applied to an EXR image. The OpenGL exposure set by setExposure, a linear multiplier, does not affect
        //! path-traced images.
        float exposure_stops = 0.f;
        //! Seed of the random numbers. The same scene, view, lighting and settings give the same image on the same device.
        uint seed = 0;
        //! Device to render on (see getLastPathTraceDevice() for the one a render used)
        PathTraceDevice device = PathTraceDevice::AUTO;
        //! Whether a GPU that has ray-tracing hardware (Vulkan ray queries, as on NVIDIA RTX cards) traces its rays with it, which makes each
        //! sample several times faster. If false, or on a GPU without it, the rays are traced in software on the GPU. The two find the same surfaces
        //! except where rounding decides: at the edge of a primitive, and between surfaces within micrometres of each other. See
        //! getLastPathTraceDevice() for what a render used.
        bool hardware_ray_tracing = true;
        //! View transform of a PNG or JPEG image (an EXR image holds the radiance itself)
        PathTraceViewTransform view_transform = PathTraceViewTransform::AGX;
        //! Distribution of the samples of each pixel
        PathTracePixelFilter pixel_filter = PathTracePixelFilter::BLACKMAN_HARRIS;
        //! Half-width in pixels of the support of the Blackman-Harris filter (Cycles' "filter width"); must be positive
        float filter_width = 1.5f;
        //! Diameter of the camera's lens aperture, in the units of the scene. 0 (the default) is a pinhole, with everything in focus; a larger aperture blurs what lies off the plane in focus.
        float aperture_diameter = 0.f;
        //! Distance along the viewing direction to the plane in focus, in the units of the scene; 0 (the default) focuses on the camera's look-at point
        float focus_distance = 0.f;
        //! Whether an EXR image also holds the albedo ("albedo.R", "albedo.G", "albedo.B"), shading normal ("N.X", "N.Y", "N.Z"), depth ("Z") and Context UUID plus one ("primitive") of the surface seen through the centre of each pixel, for
        //! compositing. Only for EXR images.
        bool write_aovs = false;
        //! Whether to pass the image through the Visualizer's own denoiser (applied to PNG, JPEG and EXR images alike). It smooths the sky light and light reflected between surfaces while keeping edges and textures; direct sunlight on the
        //! visible surfaces and the sky are left as rendered. It removes most of the noise of smooth surfaces but only some of that of a dense canopy whose leaves cover a few pixels each (see the Visualizer documentation).
        bool denoise = true;
        //! Whether a PNG or JPEG image shows the Visualizer's overlays (colorbar, text, watermark and other geometry in window-normalized coordinates) over the rendered scene, as the window does. They are drawn by OpenGL and composited in; an EXR
        //! image never has them.
        bool draw_overlays = true;
    };

    //! Light the path-traced render with a sky of the same radiance in every direction
    /**
     * The sky surrounds the scene and lights it from every direction that geometry does not block; the camera sees it where no geometry
     * is in view. The default sky is white with strength 1.
     * \param[in] color Color of the sky, sRGB-encoded as other Helios colors are.
     * \param[in] strength Radiance of the sky for a white color, in W m^-2 sr^-1 (or any consistent unit, with the exposure adjusted to suit). It must not be negative.
     * \sa renderPathTraced()
     */
    void setPathTraceSkyUniform(const helios::RGBcolor &color, float strength = 1.f);

    //! Settings of the physical sky of path-traced renders, for setPathTraceSkyNishita
    /**
     * The parameters have the meanings of those of the Nishita sky texture in Blender, so a Blender setting gives a similar sky (see
     * \ref setPathTraceSkyNishita() for how the two differ). The sun lies in the direction set by \ref setLightDirection().
     */
    struct PathTraceNishitaSky {
        //! Multiplier of the whole sky, sun included
        float strength = 1.f;
        //! Multiplier of the sun disc only
        float sun_intensity = 1.f;
        //! Whether the sky includes the sun disc, which then lights the scene and is seen by the camera
        bool sun_disc = true;
        //! Angular diameter of the sun disc in degrees, which sets how soft the edges of shadows are. It must lie strictly between 0 and 180.
        float sun_angular_diameter_degrees = 0.545f;
        //! Height of the observer above sea level in meters, from 0 to below the 60 km top of the atmosphere
        float altitude = 0.f;
        //! Multiplier of the density of air molecules, whose scattering makes the sky blue. Not negative.
        float air_density = 1.f;
        //! Multiplier of the density of aerosols: 1 is a clear day, and larger values give a whiter, hazier sky and a dimmer sun. Not negative.
        float dust_density = 1.f;
        //! Multiplier of the density of ozone, whose absorption keeps the sky blue when the sun is low. Not negative.
        float ozone_density = 1.f;
        //! Color of the ground the sky model places below the horizon, sRGB-encoded as other Helios colors are, used as its albedo. It reflects the sun and sky onto surfaces from below. The default is a mid soil brown.
        helios::RGBcolor ground_color = helios::make_RGBcolor(0.55f, 0.45f, 0.35f);
        //! Whether the camera, looking below the horizon past the scene, sees the horizon's color continued downward, blending into the ground's and fading to black about 24 degrees down, as below the horizon of Blender's sky, rather than the ground
        //! itself. Light reaching surfaces from the ground is the same either way.
        bool fade_ground_in_view = true;
    };

    //! Light the path-traced render with a physical sky computed for the sun's position
    /**
     * Sunlight is scattered once by air molecules and aerosols in a spherical atmosphere and absorbed by ozone (after Nishita et al.,
     * 1993), giving a blue sky that whitens toward the horizon and brightens around the sun, and a sun that dims and reddens as it sets.
     * The sky replaces a uniform sky set by \ref setPathTraceSkyUniform(). Below the horizon is a ground of the given color, lit by the
     * sun and sky, which lights surfaces from below. Where the camera looks below the horizon past the scene it sees, by default, the
     * horizon's color continued downward, blending into the ground's and fading to black about 24 degrees down, as Blender's sky does.
     *
     * Radiance is on the scale of Blender's Nishita sky (photometric luminance divided by 683 lm/W): a white surface in noon sun is
     * near 50, so an exposure of about -5 stops suits a sunlit scene.
     *
     * Compared with Blender's sky with the same settings, the dome is about 5% brighter in red and green and 10% in blue high in the
     * sky, because the spectral data differ (solar spectrum and Rayleigh scattering from documented sources here), and up to 20-60%
     * brighter within a few degrees of the horizon, where Blender's coarser integration along the view darkens it. The sun gives about
     * 25% more light, because Blender darkens the limb of the disc without keeping its total irradiance; a low sun is redder here,
     * because ozone absorbs its light, which Blender leaves out. A sun_intensity of 0.8 brings the sun's light close to Blender's.
     * Below the horizon Blender has no ground, so its sky gives surfaces no light from below.
     * \param[in] sky Densities, sun settings and the ground albedo.
     * \note The sky includes its own sun, so a render with this sky and a sun from \ref setPathTraceSun() raises an error; call
     * \ref disablePathTraceSun() first.
     * \sa renderPathTraced()
     */
    void setPathTraceSkyNishita(const PathTraceNishitaSky &sky);

    //! Light the path-traced render with the physical sky of a clear day at sea level
    /**
     * Equivalent to \ref setPathTraceSkyNishita(const PathTraceNishitaSky &sky) with default settings.
     */
    void setPathTraceSkyNishita();

    //! Light the path-traced render with the sun, a disc in the direction of the light source
    /**
     * The sun lies in the direction set by \ref setLightDirection(), which also lights the OpenGL view.
     * \param[in] color Color of the sunlight, sRGB-encoded as other Helios colors are.
     * \param[in] irradiance Irradiance of the sun for a white color on a surface facing it, in W m^-2 (or any consistent unit). It must not be negative.
     * \param[in] angular_diameter_degrees Angular diameter of the sun disc in degrees, which sets how soft the edges of shadows are. The real sun's is about 0.545. It must lie strictly between 0 and 180.
     * \note The sun disc lights the scene but is not drawn where the camera sees the sky.
     * \sa disablePathTraceSun(), renderPathTraced()
     */
    void setPathTraceSun(const helios::RGBcolor &color, float irradiance, float angular_diameter_degrees = 0.545f);

    //! Stop lighting the path-traced render with the sun, which is the default
    void disablePathTraceSun();

    //! Render the current view by path tracing and write it to an image file
    /**
     * The scene is traced as the Visualizer shows it: the same camera (including the default camera fitted to the scene), the same
     * Context primitives with the same colors (colormap colors when primitives are colored by data) and textures, and texture transparency.
     * Surfaces are thin sheets, the same on both faces, with their color as albedo: a glossy dielectric coat over a diffuse layer that
     * reflects and, optionally, transmits light to the other side. The coat and transmission are set per material by Context material
     * data ("render_roughness", "render_specular", "render_transmission" and "render_transmission_color"; see the plug-in documentation),
     * and normal and bump maps of the materials tilt the shading. Surfaces are lit by the sky (\ref setPathTraceSkyUniform() or
     * \ref setPathTraceSkyNishita()) and the sun (\ref setPathTraceSun(), or the sun of the physical sky), including light reflected and
     * transmitted between surfaces.
     *
     * The image format follows the file extension: ".png" and ".jpg"/".jpeg" hold the radiance multiplied by 2^exposure_stops and passed
     * through the view transform (AgX by default, or Standard: clipped to 1 and sRGB-encoded), with the Visualizer's overlays laid over it;
     * ".exr" holds the radiance itself as linear floating-point R, G and B channels, optionally with albedo, normal, depth and primitive
     * channels (see \ref PathTraceSettings).
     *
     * \param[in] output_file Path of the image file to write, relative to the working directory.
     * \param[in] settings Number of samples, bounce limit, exposure, seed, view transform, pixel filter, lens and output options.
     * \note Only Context primitives are traced. Geometry added directly to the Visualizer in 3D (rectangles, triangles, points, lines) does not
     * appear, and a warning gives its count. Overlays (the colorbar, text, watermark and other window-normalized geometry) are drawn by OpenGL
     * and composited into PNG and JPEG images; the navigation gizmo is left out, as in \ref printWindow().
     * \note Colors are used as reflectances. The OpenGL view brightens untextured colors and applies a tone curve, so a path-traced image
     * does not match it pixel for pixel even where lighting is flat.
     * \note The image has the resolution of the framebuffer (see \ref getFramebufferSize()). It is rendered on the device that
     * \ref PathTraceSettings::device chooses, a GPU where one is usable.
     */
    void renderPathTraced(const std::string &output_file, const PathTraceSettings &settings);

    //! Name of the device the last path-traced render ran on, or an empty string before the first render: "cpu", "vulkan" (a GPU, rays traced
    //! in software) or "vulkan (hardware ray tracing)" (a GPU, rays traced with its ray-tracing hardware)
    [[nodiscard]] std::string getLastPathTraceDevice() const;

    /**
     * \brief Displays an image using the provided pixel data and dimensions.
     *
     * Note that this function clears any existing geometry in the visualizer.
     *
     * \param[in] pixel_data The pixel data of the image. Each pixel requires 4 components (RGBA), and the vector size should be 4 * width_pixels * height_pixels.
     * \param[in] width_pixels The width of the image in pixels.
     * \param[in] height_pixels The height of the image in pixels.
     *
     * \note The function assumes the pixel data has a length consistent with the resolution specified by width_pixels and height_pixels.
     */
    void displayImage(const std::vector<unsigned char> &pixel_data, uint width_pixels, uint height_pixels);

    /**
     * \brief Displays an image file in the visualizer.
     *
     * Note that this function clears any existing geometry in the visualizer.
     *
     * \param[in] file_name Path to the image file to display.
     */
    void displayImage(const std::string &file_name);

    //! Display an image file in the visualizer with bounding boxes overlaid
    /**
     * Loads and displays the image exactly as \ref displayImage( const std::string & ) does, then overlays every box in `bbox_file` as a colored outline with the class name drawn on a filled chip inside the
     * box's top-left corner. Boxes are colored by class ID from a fixed palette of seven colors, so classes whose IDs differ by a multiple of seven share a color.
     *
     * \param[in] image_file Path to the image file (JPEG or PNG) to display.
     * \param[in] bbox_file Path to the bounding box annotation file for this image. See \ref readBoundingBoxFile().
     * \param[in] classes_file [optional] Path to the class name file. See \ref readBoundingBoxClassNames(). If this is empty, which is the default, a file named "classes.txt" in the same directory as `bbox_file` is used when one exists; when none exists, boxes are labeled with their numeric class ID.
     * \param[in] line_width [optional] Width of the box outlines in screen pixels. Default is 2.
     * \param[in] fontsize [optional] Size of the class label font in points. Default is 12.
     * \note As with \ref displayImage(), this function clears any existing geometry and does not return until the window is closed.
     */
    void displayImageWithBoundingBoxes(const std::string &image_file, const std::string &bbox_file, const std::string &classes_file = "", float line_width = 2.f, uint fontsize = 12);

    //! Display an image file in the visualizer with segmentation masks overlaid
    /**
     * Loads and displays the image exactly as \ref displayImage( const std::string & ) does, then overlays every mask in `mask_file` as a translucent filled polygon with a solid outline and the class name
     * drawn on a filled chip. Masks are colored by their position in the file from a fixed palette of seven colors, so each mask is colored independently of its class and two touching objects of the same
     * class remain distinguishable.
     *
     * \param[in] image_file Path to the image file (JPEG or PNG) to display.
     * \param[in] mask_file Path to the COCO JSON segmentation mask file for this image. See \ref readSegmentationMaskFile().
     * \param[in] fill_opacity [optional] Opacity of the translucent polygon fill, between 0 and 1. Default is 0.4. A value of 0 draws the outline without a fill.
     * \param[in] line_width [optional] Width of the mask outlines in screen pixels. Default is 2.
     * \param[in] fontsize [optional] Size of the class label font in points. Default is 12.
     * \param[in] show_labels [optional] Whether to draw the class name chip on each mask. Default is true. Pass false to see the masks alone, which is useful when many masks overlap and their chips would cover the image.
     * \note As with \ref displayImage(), this function clears any existing geometry and does not return until the window is closed.
     * \note The fill is computed by an even-odd scanline fill in image pixel space, so it is correct even for a contour that crosses itself. The contours written by RadiationModel::writeImageSegmentationMasks() are traced around a pixel mask and are routinely not simple polygons, because a traced boundary crosses itself wherever the mask narrows to a one-pixel neck.
     */
    void displayImageWithSegmentationMasks(const std::string &image_file, const std::string &mask_file, float fill_opacity = 0.4f, float line_width = 2.f, uint fontsize = 12, bool show_labels = true);

    //! Get R-G-B pixel data in the current display window
    /**
     * \param[out] buffer Pixel data. The data is stored as r-g-b * column * row, with row 0 at the TOP of the image. So indices (0,1,2) would be the RGB values for row 0 and column 0 (the top-left pixel), indices (3,4,5) would be RGB values for row
     * 0 and column 1, and so on. This is the orientation of an image saved by \ref printWindow(const char*, const std::string&) "printWindow()" and of \ref getPixelUUIDs() and \ref getDepthImage(), so the same index is the same pixel in all of them.
     * \note The buffer must hold `3*width*height` elements, where width and height come from \ref getFramebufferSize() — **not** from \ref getWindowSize() and not from the dimensions passed to the constructor. On a high-DPI (Retina) display the
     * framebuffer is larger than the window, typically by a factor of two per axis, so sizing the buffer from the window dimensions overflows it. Prefer the std::vector overload, which allocates correctly on the caller's behalf.
     * \note This reads back the frame last rendered and renders nothing itself. Call \ref plotUpdate() first: an error is raised if no frame has been rendered, or if anything drawn by the Visualizer (its geometry, camera, colours, lighting,
     * background, colorbar and so on) has changed since the last render. A change to the Context reaches the Visualizer only when it renders, so the pixels show the Context as it was then. \ref printWindow(const char*, const std::string&)
     * "printWindow()" renders the frame itself when needed.
     */
    void getWindowPixelsRGB(uint *buffer) const;

    //! Get R-G-B pixel data in the current display window
    /**
     * Resizes the vector to the current framebuffer dimensions, so it cannot be undersized by the caller.
     * \param[out] pixel_data Pixel data, stored as r-g-b * column * row, with row 0 at the TOP of the image (see \ref getWindowPixelsRGB(uint*) const).
     * \param[out] width_pixels Width of the returned image in pixels
     * \param[out] height_pixels Height of the returned image in pixels
     * \note This reads back the frame last rendered and renders nothing itself. Call \ref plotUpdate() first: an error is raised if no frame has been rendered, or if anything drawn by the Visualizer (its geometry, camera, colours, lighting,
     * background, colorbar and so on) has changed since the last render. A change to the Context reaches the Visualizer only when it renders, so the pixels show the Context as it was then. \ref printWindow(const char*, const std::string&)
     * "printWindow()" renders the frame itself when needed.
     */
    void getWindowPixelsRGB(std::vector<uint> &pixel_data, uint &width_pixels, uint &height_pixels) const;

    //! Get the normalized depth map of the current view
    /**
     * \param[out] buffer Normalized depth of each pixel, as described for the overload of getDepthMap() that takes a std::vector. The buffer must hold `width*height` elements as reported by \ref getWindowSize().
     * \note This overload cannot be used where the framebuffer is larger than the window, as on a high-DPI display, because the depth map then does not fit in a buffer of that size; an error is raised. Use the std::vector overload, which sizes the buffer itself.
     */
    [[deprecated]]
    void getDepthMap(float *buffer);

    //! Get the normalized depth map of the current view
    /**
     * The values are the non-linear depth buffer values of the current frame, rescaled between the nearest and farthest of them and inverted, so that 255 is the nearest surface in view and 0 the farthest
     * (including background). This is the image shown by \ref plotDepthMap(). It is not a distance: use \ref getDepthImage() for depth in world units.
     *
     * \param[out] depth_pixels Normalized depth of each pixel in the range 0 to 255, row-major with row 0 at the TOP of the image, the orientation of \ref getDepthImage(), \ref getPixelUUIDs() and \ref getWindowPixelsRGB(uint*) const.
     * \param[out] width_pixels Width of the returned image in pixels, which is the framebuffer width (see \ref getFramebufferSize()).
     * \param[out] height_pixels Height of the returned image in pixels, which is the framebuffer height.
     */
    void getDepthMap(std::vector<float> &depth_pixels, uint &width_pixels, uint &height_pixels);

    //! Get the distance from the camera to the nearest surface in each pixel of the current view
    /**
     * The depth is the distance in world units from the camera to the visible surface, measured along the camera viewing direction. Geometry lying in the plane through a point perpendicular to the viewing direction
     * therefore has one depth across the whole image. This is the same definition of depth as the camera depth images of the radiation plug-in (RadiationModel::writeDepthImageData()).
     *
     * The call renders its own pass from the current Context geometry and camera, including the default camera fitted to the scene when none was set, so it describes the same view as an image saved by \ref printWindow(const char*, const std::string&) "printWindow()". It does not render the colour image.
     *
     * \param[out] depth_pixels Depth of each pixel, row-major with row 0 at the TOP of the image, which is the orientation of an image saved by printWindow(). Pixels in which no geometry is visible hold -1.
     * \param[out] width_pixels Width of the returned image in pixels, which is the framebuffer width (see \ref getFramebufferSize()).
     * \param[out] height_pixels Height of the returned image in pixels, which is the framebuffer height.
     * \note Geometry nearer to the camera than the near clipping plane is not visible in the rendered image, and is likewise absent here. The near plane lies at 5 percent of the distance from the camera to its look-at point, and no nearer than 0.1.
     * \note Semi-transparent primitives (color alpha less than 1) are treated as opaque: the depth is that of the nearest surface whether or not it can be seen through.
     * \note Lines and points added to the Visualizer have no depth: the depth is that of the surface behind them. The same is true of the sky dome and of 2D overlays (colorbar, watermark, text), so a pixel showing
     * only these holds -1.
     */
    void getDepthImage(std::vector<float> &depth_pixels, uint &width_pixels, uint &height_pixels);

    //! Get the Context primitive visible in each pixel of the current view
    /**
     * This is the pixel-to-primitive map from which bounding boxes and segmentation masks are computed. It is exact: it does not depend on primitive colors, lighting, or the anti-aliasing the Visualizer was created
     * with, and producing it does not modify the Context.
     *
     * The call renders its own pass from the current Context geometry and camera, including the default camera fitted to the scene when none was set, so it describes the same view as an image saved by \ref printWindow(const char*, const std::string&) "printWindow()". It does not render the colour image.
     *
     * \param[out] pixel_UUIDs UUID of the Context primitive visible in each pixel plus one, row-major with row 0 at the TOP of the image. Pixels in which no Context primitive is visible hold 0. That includes
     * background, and pixels covered by a rectangle or triangle that was added directly to the Visualizer (which hides what is behind it but is not a Context primitive).
     * \param[out] width_pixels Width of the returned image in pixels, which is the framebuffer width (see \ref getFramebufferSize()).
     * \param[out] height_pixels Height of the returned image in pixels, which is the framebuffer height.
     * \note A primitive whose texture has a transparency channel is visible only where its texture is opaque, as in the rendered image.
     * \note A semi-transparent primitive (color alpha less than 1) is treated as opaque: it is reported where it is the nearest surface, and what is seen through it is not.
     * \note The sky dome and 2D overlays (colorbar, watermark, text) are not part of the map, although they do appear in a saved image.
     * \note Lines and points added to the Visualizer are likewise not part of the map and do not hide the primitives behind them, although they do appear in a saved image.
     */
    void getPixelUUIDs(std::vector<uint> &pixel_UUIDs, uint &width_pixels, uint &height_pixels);

    //! Get the Context primitive visible in each pixel of a rectangle of the current view
    /**
     * Identical, pixel for pixel, to the matching rectangle of \ref getPixelUUIDs(std::vector<uint>&, uint&, uint&) "getPixelUUIDs()", but only the rectangle is rendered and read back, which is faster when it is a
     * small part of the image (for example the screen box of one object).
     *
     * \param[out] pixel_UUIDs UUID of the Context primitive visible in each pixel of the rectangle plus one, or 0 where none is visible. Row-major with row 0 at the TOP of the rectangle, and \p width * \p height long.
     * \param[in] x0 Column of the rectangle's left edge, in pixels from the left of the image.
     * \param[in] y0 Row of the rectangle's top edge, in pixels from the top of the image.
     * \param[in] width Width of the rectangle in pixels.
     * \param[in] height Height of the rectangle in pixels.
     * \note The rectangle must lie within the framebuffer (see \ref getFramebufferSize()) and must not be empty, or an error is raised.
     */
    void getPixelUUIDs(std::vector<uint> &pixel_UUIDs, uint x0, uint y0, uint width, uint height);

    //! Get the distance to the nearest surface in each pixel of a rectangle of the current view
    /**
     * Identical, pixel for pixel, to the matching rectangle of \ref getDepthImage(std::vector<float>&, uint&, uint&) "getDepthImage()", but only the rectangle is rendered and read back.
     *
     * \param[out] depth_pixels Depth of each pixel of the rectangle, or -1 where nothing is visible. Row-major with row 0 at the TOP of the rectangle, and \p width * \p height long.
     * \param[in] x0 Column of the rectangle's left edge, in pixels from the left of the image.
     * \param[in] y0 Row of the rectangle's top edge, in pixels from the top of the image.
     * \param[in] width Width of the rectangle in pixels.
     * \param[in] height Height of the rectangle in pixels.
     * \note The rectangle must lie within the framebuffer (see \ref getFramebufferSize()) and must not be empty, or an error is raised.
     */
    void getDepthImage(std::vector<float> &depth_pixels, uint x0, uint y0, uint width, uint height);

    //! Get both the pixel-to-primitive map and the depth image of the current view from a single render
    /**
     * Gives the same results as \ref getPixelUUIDs(std::vector<uint>&, uint&, uint&) "getPixelUUIDs()" and \ref getDepthImage(std::vector<float>&, uint&, uint&) "getDepthImage()", which render the same
     * annotation pass, so asking for both through this call costs one render instead of two.
     *
     * \param[out] pixel_UUIDs UUID of the Context primitive visible in each pixel plus one, or 0 where none is visible. Row-major with row 0 at the TOP of the image.
     * \param[out] depth_pixels Depth of each pixel, or -1 where nothing is visible. Same layout as \p pixel_UUIDs.
     * \param[out] width_pixels Width of the returned images in pixels, which is the framebuffer width (see \ref getFramebufferSize()).
     * \param[out] height_pixels Height of the returned images in pixels, which is the framebuffer height.
     */
    void getPixelUUIDsAndDepth(std::vector<uint> &pixel_UUIDs, std::vector<float> &depth_pixels, uint &width_pixels, uint &height_pixels);

    //! Get both the pixel-to-primitive map and the depth image of a rectangle of the current view from a single render
    /**
     * The rectangle counterpart of \ref getPixelUUIDsAndDepth(std::vector<uint>&, std::vector<float>&, uint&, uint&) "getPixelUUIDsAndDepth()": identical, pixel for pixel, to the matching rectangles of
     * the whole-image maps, with only the rectangle rendered and read back.
     *
     * \param[out] pixel_UUIDs UUID of the Context primitive visible in each pixel of the rectangle plus one, or 0 where none is visible. Row-major with row 0 at the TOP of the rectangle.
     * \param[out] depth_pixels Depth of each pixel of the rectangle, or -1 where nothing is visible. Same layout as \p pixel_UUIDs.
     * \param[in] x0 Column of the rectangle's left edge, in pixels from the left of the image.
     * \param[in] y0 Row of the rectangle's top edge, in pixels from the top of the image.
     * \param[in] width Width of the rectangle in pixels.
     * \param[in] height Height of the rectangle in pixels.
     * \note The rectangle must lie within the framebuffer (see \ref getFramebufferSize()) and must not be empty, or an error is raised.
     */
    void getPixelUUIDsAndDepth(std::vector<uint> &pixel_UUIDs, std::vector<float> &depth_pixels, uint x0, uint y0, uint width, uint height);

    //! Write bounding boxes for the current view based on primitive data labels, in Ultralytics YOLO format
    /**
     * Objects are identified by a primitive data label of type `uint` or `int`: all visible primitives carrying the same value of the label form one object, and one box is written per distinct value. Primitives
     * without the label are not annotated. This is the labeling convention of RadiationModel::writeImageBoundingBoxes(), and the boxes are computed and written by the same routine (helios::annotation::writeLabelBoundingBoxes()).
     *
     * A box encloses whole every pixel in which the object is visible, so even an object visible in a single pixel has a box.
     *
     * The boxes are written to a text file named after the image with its extension replaced by ".txt", and describe the view at the time of the call. Save the image itself with \ref printWindow(const char*, const std::string&) "printWindow()".
     * The output can be checked with \ref displayImageWithBoundingBoxes().
     *
     * \param[in] primitive_data_label Name of the primitive data label. Primitive data must have type `uint` or `int`.
     * \param[in] object_class_ID Object class ID to write for the objects of this label.
     * \param[in] image_file Name of the image file these boxes annotate. Only its stem is used, to name the output file.
     * \param[in] classes_txt_file [optional] Name of the text file to write class names to, within `image_path`. Each line holds a class ID and the data label it was given for.
     * \param[in] image_path [optional] Directory in which the output files are written. By default, the current working directory.
     */
    void writeImageBoundingBoxes(const std::string &primitive_data_label, uint object_class_ID, const std::string &image_file, const std::string &classes_txt_file = "classes.txt", const std::string &image_path = "./");

    //! Write bounding boxes for the current view based on several primitive data labels, in Ultralytics YOLO format
    /**
     * See \ref writeImageBoundingBoxes(const std::string&, uint, const std::string&, const std::string&, const std::string&) "writeImageBoundingBoxes()". Each data label is a class of object.
     *
     * \param[in] primitive_data_label Names of the primitive data labels. Primitive data must have type `uint` or `int`.
     * \param[in] object_class_ID Object class ID to write for the objects of each label, in the same order as primitive_data_label.
     * \param[in] image_file Name of the image file these boxes annotate. Only its stem is used, to name the output file.
     * \param[in] classes_txt_file [optional] Name of the text file to write class names to, within `image_path`.
     * \param[in] image_path [optional] Directory in which the output files are written. By default, the current working directory.
     */
    void writeImageBoundingBoxes(const std::vector<std::string> &primitive_data_label, const std::vector<uint> &object_class_ID, const std::string &image_file, const std::string &classes_txt_file = "classes.txt",
                                 const std::string &image_path = "./");

    //! Write bounding boxes for the current view based on object data labels, in Ultralytics YOLO format
    /**
     * As \ref writeImageBoundingBoxes(const std::string&, uint, const std::string&, const std::string&, const std::string&) "writeImageBoundingBoxes()", except that the label is read from the data of each
     * primitive's parent compound object. Primitives that belong to no object are not annotated.
     *
     * \param[in] object_data_label Name of the object data label. Object data must have type `uint` or `int`.
     * \param[in] object_class_ID Object class ID to write for the objects of this label.
     * \param[in] image_file Name of the image file these boxes annotate. Only its stem is used, to name the output file.
     * \param[in] classes_txt_file [optional] Name of the text file to write class names to, within `image_path`.
     * \param[in] image_path [optional] Directory in which the output files are written. By default, the current working directory.
     */
    void writeImageBoundingBoxes_ObjectData(const std::string &object_data_label, uint object_class_ID, const std::string &image_file, const std::string &classes_txt_file = "classes.txt", const std::string &image_path = "./");

    //! Write bounding boxes for the current view based on several object data labels, in Ultralytics YOLO format
    /**
     * \param[in] object_data_label Names of the object data labels. Object data must have type `uint` or `int`.
     * \param[in] object_class_ID Object class ID to write for the objects of each label, in the same order as object_data_label.
     * \param[in] image_file Name of the image file these boxes annotate. Only its stem is used, to name the output file.
     * \param[in] classes_txt_file [optional] Name of the text file to write class names to, within `image_path`.
     * \param[in] image_path [optional] Directory in which the output files are written. By default, the current working directory.
     */
    void writeImageBoundingBoxes_ObjectData(const std::vector<std::string> &object_data_label, const std::vector<uint> &object_class_ID, const std::string &image_file, const std::string &classes_txt_file = "classes.txt",
                                            const std::string &image_path = "./");

    //! Write segmentation masks for the current view based on primitive data labels, in COCO JSON format
    /**
     * Objects are identified by a primitive data label of type `uint` or `int`, as for \ref writeImageBoundingBoxes(const std::string&, uint, const std::string&, const std::string&, const std::string&) "writeImageBoundingBoxes()".
     * Each connected region of pixels sharing one value of the label becomes one annotation holding the outline of that region, so an object that is split in two by something in front of it yields two annotations.
     * The masks describe objects as they appear: parts hidden behind other geometry are not included. This is the convention of RadiationModel::writeImageSegmentationMasks(), and the masks are computed and written by
     * the same routine (helios::annotation::writeLabelSegmentationMasks()). A region of only one or two pixels is too small to outline and is not written.
     *
     * The masks describe the view at the time of the call. The output can be checked with \ref displayImageWithSegmentationMasks().
     *
     * \param[in] primitive_data_label Name of the primitive data label. Primitive data must have type `uint` or `int`.
     * \param[in] object_class_ID Object class ID (COCO category ID) to write for the objects of this label.
     * \param[in] json_filename Name of the output JSON file, which may include a path. ".json" is appended if it has no such extension.
     * \param[in] image_file Name of the image file these masks annotate, which must already exist (see \ref printWindow(const char*, const std::string&) "printWindow()").
     * \param[in] data_attribute_labels [optional] Primitive or object data labels of type `int`, `uint`, `float` or `double` whose mean value over the pixels of each mask is written to that annotation's "attributes".
     * A label that exists as both is read from primitive data. Labels that do not exist are ignored.
     * \param[in] append_file [optional] If true, the annotations are added to the COCO JSON file if it already exists, so that one file can describe many images. If false, a new file is written.
     */
    void writeImageSegmentationMasks(const std::string &primitive_data_label, uint object_class_ID, const std::string &json_filename, const std::string &image_file, const std::vector<std::string> &data_attribute_labels = {},
                                     bool append_file = false);

    //! Write segmentation masks for the current view based on several primitive data labels, in COCO JSON format
    /**
     * \param[in] primitive_data_label Names of the primitive data labels. Primitive data must have type `uint` or `int`.
     * \param[in] object_class_ID Object class ID (COCO category ID) to write for the objects of each label, in the same order as primitive_data_label.
     * \param[in] json_filename Name of the output JSON file, which may include a path. ".json" is appended if it has no such extension.
     * \param[in] image_file Name of the image file these masks annotate, which must already exist.
     * \param[in] data_attribute_labels [optional] Primitive or object data labels whose mean value over the pixels of each mask is written to that annotation's "attributes".
     * \param[in] append_file [optional] If true, the annotations are added to an existing COCO JSON file. If false, a new file is written.
     */
    void writeImageSegmentationMasks(const std::vector<std::string> &primitive_data_label, const std::vector<uint> &object_class_ID, const std::string &json_filename, const std::string &image_file,
                                     const std::vector<std::string> &data_attribute_labels = {}, bool append_file = false);

    //! Write segmentation masks for the current view based on object data labels, in COCO JSON format
    /**
     * As \ref writeImageSegmentationMasks(const std::string&, uint, const std::string&, const std::string&, const std::vector<std::string>&, bool) "writeImageSegmentationMasks()", except that the label is read
     * from the data of each primitive's parent compound object. Primitives that belong to no object are not annotated.
     *
     * \param[in] object_data_label Name of the object data label. Object data must have type `uint` or `int`.
     * \param[in] object_class_ID Object class ID (COCO category ID) to write for the objects of this label.
     * \param[in] json_filename Name of the output JSON file, which may include a path. ".json" is appended if it has no such extension.
     * \param[in] image_file Name of the image file these masks annotate, which must already exist.
     * \param[in] data_attribute_labels [optional] Primitive or object data labels whose mean value over the pixels of each mask is written to that annotation's "attributes".
     * \param[in] append_file [optional] If true, the annotations are added to an existing COCO JSON file. If false, a new file is written.
     */
    void writeImageSegmentationMasks_ObjectData(const std::string &object_data_label, uint object_class_ID, const std::string &json_filename, const std::string &image_file, const std::vector<std::string> &data_attribute_labels = {},
                                                bool append_file = false);

    //! Write segmentation masks for the current view based on several object data labels, in COCO JSON format
    /**
     * \param[in] object_data_label Names of the object data labels. Object data must have type `uint` or `int`.
     * \param[in] object_class_ID Object class ID (COCO category ID) to write for the objects of each label, in the same order as object_data_label.
     * \param[in] json_filename Name of the output JSON file, which may include a path. ".json" is appended if it has no such extension.
     * \param[in] image_file Name of the image file these masks annotate, which must already exist.
     * \param[in] data_attribute_labels [optional] Primitive or object data labels whose mean value over the pixels of each mask is written to that annotation's "attributes".
     * \param[in] append_file [optional] If true, the annotations are added to an existing COCO JSON file. If false, a new file is written.
     */
    void writeImageSegmentationMasks_ObjectData(const std::vector<std::string> &object_data_label, const std::vector<uint> &object_class_ID, const std::string &json_filename, const std::string &image_file,
                                                const std::vector<std::string> &data_attribute_labels = {}, bool append_file = false);

    //! Write the depth image of the current view to a text file
    /**
     * The file holds one line per image row, starting from the top of the image, with the depth of each pixel in that row separated by spaces. See \ref getDepthImage() for the definition of depth. Pixels in which
     * no geometry is visible are written as -1.
     *
     * \param[in] filename Name of the text file to write, which may include a path.
     */
    void writeDepthImageData(const std::string &filename);

    //! Write the depth image of the current view to an EXR file, with lossless float compression
    /**
     * See \ref getDepthImage() for the definition of depth. Pixels in which no geometry is visible are written as -1.
     *
     * \param[in] filename Name of the EXR file to write, which may include a path.
     */
    void writeDepthImageDataEXR(const std::string &filename);

    //! Write the depth image of the current view as a grayscale JPEG image, normalized between the nearest depth and a maximum depth
    /**
     * The nearest visible surface is white and anything at or beyond the maximum depth is black. Pixels in which no geometry is visible are treated as lying at the maximum depth.
     *
     * \param[in] filename Name of the JPEG file to write, which may include a path.
     * \param[in] max_depth Depth that maps to black, in world units (e.g., the far side of the scene). Must be greater than zero.
     */
    void writeNormDepthImage(const std::string &filename, float max_depth);

    //! Get the size of the display window in pixels
    /**
     * \param[out] width Width of the display window in pixels
     * \param[out] height Height of the display window in pixels
     */
    void getWindowSize(uint &width, uint &height) const;

    //! Get the size of the framebuffer in pixels
    /**
     * \param[out] width Width of the framebuffer in pixels
     * \param[out] height Height of the framebuffer in pixels
     */
    void getFramebufferSize(uint &width, uint &height) const;

    //! Clear all geometry previously added to the visualizer
    /**
     * Light sources are not geometry and are left in place; they are removed with \ref deleteLightSource().
     */
    void clearGeometry();

    //! Clear all Context geometry previously added to the visualizer
    void clearContextGeometry();

    //! Close the graphics window
    void closeWindow() const;

    /**
     * \brief Retrieves the background color of the visualizer.
     *
     * \return The current background color as an RGBcolor object.
     */
    [[nodiscard]] helios::RGBcolor getBackgroundColor() const;

    /**
     * \brief Retrieves the current camera position.
     *
     * \return A vector containing the camera look-at center and the camera eye location as two elements of type helios::vec3.
     */
    [[nodiscard]] std::vector<helios::vec3> getCameraPosition() const;

    /**
     * \brief Clears the primitive colors based on primitive data from a previous call to colorContextPrimitivesByData() or colorContextPrimitivesByObjectData().
     */
    void clearColor();

    /**
     * \brief Retrieves the window associated with the Visualizer.
     *
     * \return Pointer to the window object.
     */
    [[nodiscard]] void *getWindow() const;

    /**
     * \brief Calculates the perspective transformation matrix for mapping between two quadrilaterals.
     *
     * \return 4x4 perspective transformation matrix.
     */
    [[nodiscard]] glm::mat4 getPerspectiveTransformationMatrix() const;

    //! Point cloud culling configuration methods
    /**
     * \brief Enable or disable point cloud culling optimization
     * \param[in] enabled True to enable culling, false to disable
     */
    void setPointCullingEnabled(bool enabled);

    /**
     * \brief Set the minimum number of points required to trigger culling
     * \param[in] threshold Point count threshold for enabling culling
     */
    void setPointCullingThreshold(size_t threshold);

    /**
     * \brief Set the maximum rendering distance for points
     * \param[in] distance Maximum distance in world units (0 = auto-calculate)
     */
    void setPointMaxRenderDistance(float distance);

    /**
     * \brief Set the level-of-detail factor for distance-based culling
     * \param[in] factor LOD factor (higher values = more aggressive culling)
     */
    void setPointLODFactor(float factor);

    /**
     * \brief Get point cloud rendering performance metrics
     * \param[out] total_points Total number of points in the scene
     * \param[out] rendered_points Number of points actually rendered after culling
     * \param[out] culling_time_ms Time spent on culling in milliseconds
     */
    void getPointRenderingMetrics(size_t &total_points, size_t &rendered_points, float &culling_time_ms) const;

private:
    //! Helper function to round a value to a "nice" number (1, 2, or 5 times a power of 10)
    /**
     * \param[in] value The value to round
     * \param[in] round If true, round to nearest nice number; if false, round up
     * \return The rounded "nice" number
     */
    static double niceNumber(double value, bool round);

    //! Helper function to format a tick label with appropriate precision
    /**
     * \param[in] value The tick value to format
     * \param[in] spacing The spacing between ticks
     * \param[in] isIntegerData Whether the data represents integer values
     * \return The formatted label string
     */
    static std::string formatTickLabel(double value, double spacing, bool isIntegerData);

    //! Generate optimal tick values using nice numbers algorithm
    /**
     * Tick bounds are extended outward to the next "nice" number past the data, which is the
     * correct behavior for general axis labeling. For a colorbar, whose ends are fixed at the
     * colormap limits, use generateColorbarTicks() instead.
     * \param[in] dataMin Minimum data value
     * \param[in] dataMax Maximum data value
     * \param[in] isIntegerData Whether the data represents integer values
     * \param[in] targetTicks Target number of ticks (default 5)
     * \return Vector of tick values
     */
    static std::vector<float> generateNiceTicks(float dataMin, float dataMax, bool isIntegerData, int targetTicks = 5);

    //! Generate "nice" tick values confined to the colorbar range [cmin, cmax]
    /**
     * Unlike generateNiceTicks(), which extends outward past the data for true axis semantics,
     * every returned tick lies within [cmin, cmax] because a colorbar has hard ends. At least two
     * ticks are returned whenever cmax > cmin and both are finite, falling back to progressively
     * finer "nice" spacings and finally to the range endpoints if no nice grid fits.
     *
     * This is called from the rendering path, so degenerate input (non-finite limits, or a range
     * that is empty or narrower than 1e-10) returns a single-tick vector rather than throwing.
     *
     * \param[in] cmin Lower colorbar limit
     * \param[in] cmax Upper colorbar limit
     * \param[in] isIntegerData Whether the data represents integer values
     * \param[in] targetTicks Target number of ticks
     * \param[out] tick_spacing_out If non-null, receives the spacing used to generate the ticks. This is the generating spacing, not one derived from the returned values, so it remains correct when the endpoint fallback produces non-uniform ticks.
     * \return Vector of tick values, all within [cmin, cmax]
     */
    static std::vector<float> generateColorbarTicks(float cmin, float cmax, bool isIntegerData, int targetTicks, double *tick_spacing_out = nullptr);

    /**
     * \brief Retrieves the size of the framebuffer.
     *
     * \return A vector containing the width and height of the framebuffer.
     */
    [[nodiscard]] std::vector<uint> getFrameBufferSize() const;

    //! Read pixels from offscreen framebuffer for internal use by printWindow
    std::vector<helios::RGBcolor> readOffscreenPixels() const;

    //! Read RGBA pixels from offscreen framebuffer for internal use by printWindow (with optional transparency)
    /**
     * \param[in] read_alpha If true, reads RGBA pixels; if false, reads RGB pixels with opaque alpha
     * \return Vector of RGBA color values
     */
    std::vector<helios::RGBAcolor> readOffscreenPixelsRGBA(bool read_alpha) const;

    /**
     * \brief Sets the size of the frame buffer.
     *
     * \param[in] width Width of the frame buffer
     * \param[in] height Height of the frame buffer
     */
    void setFrameBufferSize(int width, int height);

    /**
     * \brief Retrieves the primary shader used by the visualizer.
     *
     * \return The primary shader.
     */
    [[nodiscard]] Shader getPrimaryShader() const;

    /**
     * \brief Calculates and returns the view matrix for the camera.
     *
     * \return The view matrix representing the camera's position and orientation in the scene.
     */
    [[nodiscard]] glm::mat4 getViewMatrix() const;

    /**
     * \brief Retrieves the primary lighting model of the visualizer.
     *
     * \return The primary lighting model.
     */
    [[nodiscard]] LightingModel getPrimaryLightingModel();

    /**
     * \brief Retrieves the depth texture identifier.
     *
     * \return Identifier of the depth texture as an unsigned integer.
     */
    [[nodiscard]] uint getDepthTexture() const;

    void openWindow();

    void createOffscreenContext();

    //! Create a headless OpenGL context through EGL, with no display server of any kind
    /**
     * The GLFW headless path is a hidden 1x1 window, which still needs X11 or Wayland; on a batch
     * compute node there is neither, and glfwInit() itself fails. EGL's device platform binds
     * directly to the GPU, so this is the only way to rasterize on a cluster -- and it is hardware
     * accelerated, not a software fallback.
     *
     * Available on Linux only, and only when the build found EGL. Leaves the GLFW window pointer
     * null, so every GLFW-specific operation must be guarded on it.
     *
     * \return True if an EGL context was created and made current; false if EGL is unavailable or
     * no device could provide an OpenGL 3.3 context, in which case the caller falls back to GLFW.
     */
    bool createEGLContext();

    //! Release the EGL context and display created by createEGLContext(), if any
    /**
     * The EGL display of a device is shared by every Visualizer rendering on that device, so it is terminated only when the last
     * of them releases it. Terminating it earlier destroyed the contexts of the Visualizers still using it.
     */
    void destroyEGLContext();

    //! Make this Visualizer's OpenGL context current on the calling thread
    /**
     * OpenGL calls act on whichever context is current, and each Visualizer owns its own context. Every method that issues OpenGL
     * calls makes its own context current first, so that a Visualizer never draws into, reads back from, or deletes the objects of
     * another Visualizer that was created, drawn or destroyed since. Raises an error if the context cannot be made current.
     * \param[in] caller Name of the calling method, for the error message.
     */
    void makeContextCurrent(const char *caller) const;

    //! Try to make this Visualizer's OpenGL context current, without raising an error
    /**
     * \return True if this Visualizer has an OpenGL context and it is now current; false if it has none or it could not be made current.
     * \sa makeContextCurrent()
     */
    [[nodiscard]] bool tryMakeContextCurrent() const noexcept;

    //! Create the shadow-map framebuffer and the depth texture array holding the shadow cascades
    /**
     * Called lazily the first time shadowed lighting is actually rendered, in both windowed
     * and headless modes. The cascades are large (see shadow_buffer_size), so deferring them
     * avoids allocating them for the many Visualizer instances that never enable shadows.
     * Does nothing if the framebuffer has already been created.
     */
    void createShadowFramebuffer();

    //! Compute the cascades and render the scene's depth into each layer of the shadow map
    /**
     * Leaves the shadow framebuffer bound; the caller binds its own target framebuffer afterwards.
     * \sa computeShadowCascades()
     */
    void renderShadowCascades();

    //! Draw the shadow maps of the light sources whose shadows are out of date
    /**
     * The shadow map of a light source holds, for each direction from its center, the distance to the nearest geometry, on the six faces of a cube. It does
     * not depend on the camera, so it is drawn again only when the geometry that casts shadows or the light source itself has changed. Leaves the light
     * source shadow framebuffer bound; the caller binds its own target framebuffer afterwards.
     */
    void renderLightSourceShadowMaps();

    //! Create or enlarge the texture and framebuffer that hold the shadow maps of the light sources
    /**
     * Any shadow maps drawn before are discarded, so every light source is left without one.
     * \param[in] slot_count Number of light sources the texture must have room for.
     */
    void createLightSourceShadowFramebuffer(uint slot_count);

    //! Recompute the bounds of the geometry that casts shadows, if the geometry has changed since they were computed
    void updateShadowCasterBounds();

    //! Upload the current cascade parameters to a shader that performs the shadow lookup
    /**
     * \param[in] shader Primary or line shader, which must be the shader currently in use.
     */
    void setShadowCascadeUniforms(const Shader &shader) const;

    //! Draw the depth of the opaque surfaces into the bound framebuffer ahead of the color pass, when that saves work
    /**
     * With a lighting model, the color pass lights and shadows every fragment it draws. Where surfaces overlap on screen, as the leaves of a canopy do, most
     * of those fragments are then hidden by nearer ones. Drawing the depth of the opaque surfaces first, with a shader that does no lighting, lets the color
     * pass reject the hidden fragments by their depth before lighting them. The image is the one the color pass draws without it.
     *
     * The framebuffer the color pass will draw into must be bound and cleared, and updatePerspectiveTransformation() called. Leaves primaryShader in use.
     * Does nothing when disabled (see disableDepthPrepass()); with LIGHTING_NONE, where a fragment costs too little for a second pass over the geometry to
     * pay; or where polygon edges are being smoothed into a framebuffer that is not multisampled, since the smoothed edge of a surface is blended with what
     * is behind it and the pre-pass would hide that.
     */
    void renderDepthPrepass() const;

    //! Upload the lighting, material and color state of the frame to a shader that shades fragments
    /**
     * Uploads everything the fragment shader reads that is not a transformation matrix or a texture binding: the shadow cascades, the directional light, the
     * light sources, the lighting model, the color pipeline, the camera position and the material parameters. Every pass that draws shaded fragments calls
     * this, so that no pass depends on state left in the shader by an earlier one.
     * \param[in] shader Primary or line shader, which must be the shader currently in use.
     */
    void uploadFrameUniforms(const Shader &shader) const;

    //! Create the 1x1x1 placeholder depth texture array used until a real shadow map exists
    /** \sa shadow_map_placeholder_texture */
    void createShadowMapPlaceholderTexture();

    //! Bind the shadow maps to their texture units for the currently active shader
    /**
     * Binds \ref depthTexture to texture unit 1, or \ref shadow_map_placeholder_texture when no shadow map has
     * been created yet, and points the `shadowMap` sampler at it. Binds \ref light_source_shadow_texture, or the placeholder
     * when no light source has cast a shadow yet, to texture units 14 and 15, which the `lightSourceShadowMap` and
     * `lightSourceShadowDepth` samplers read.
     */
    void bindShadowMap() const;

    //! Setup offscreen framebuffer for headless rendering
    void setupOffscreenFramebuffer();

    //! Clean up offscreen framebuffer resources
    void cleanupOffscreenFramebuffer();

    //! Switch rendering target to offscreen buffer
    void renderToOffscreenBuffer();

    //! Remove background rectangle (helper for background mode switching)
    void removeBackgroundRectangle();

    //! Set background to use gradient texture (default background mode)
    void setBackgroundGradient();

    //! Callback when the window framebuffer is resized
    static void framebufferResizeCallback(GLFWwindow *window, int width, int height);

    /**
     * \brief Callback function to handle window resizing.
     *
     * \param[in] window Pointer to the GLFW window being resized.
     * \param[in] width The new width of the window.
     * \param[in] height The new height of the window.
     */
    static void windowResizeCallback(GLFWwindow *window, int width, int height);

    /**
     * \brief Initializes the visualizer with specified configuration.
     *
     * \param[in] window_width_pixels Width of the window in pixels.
     * \param[in] window_height_pixels Height of the window in pixels.
     * \param[in] aliasing_samples Number of aliasing samples for rendering.
     * \param[in] window_decorations Indicates whether window decorations (e.g., borders, title bar) should be enabled.
     * \param[in] headless_mode [optional] If true, skips creation of the OpenGL window.
     */
    void initialize(uint window_width_pixels, uint window_height_pixels, int aliasing_samples, bool window_decorations, bool headless_mode);

    /**
     * \brief Renders the geometry using the current shader program.
     *
     * \param[in] shadow Indicates whether shadows should be included in the rendering process.
     */
    void render(bool shadow) const;

    /**
     * \brief Transfers buffer data to the GPU and sets up related textures.
     *
     * This function handles the transfer of updated geometry and texture data to GPU memory, ensuring
     * that changes in the application's data structures are properly reflected in rendering.
     */
    void transferBufferData();

    //! Uploads all textures to the texture array and updates UV rescaling.
    void transferTextureData();

    //! Uploads the normal maps registered by buildPhongMaterialTable() to the normal-map texture array, or a one-texel placeholder when there are none
    void transferNormalMapData();

    /**
     * \brief Registers a texture file and obtains its unique texture ID.
     *
     * \param[in] texture_file Path to the texture file to be registered.
     * \return A unique texture ID associated with the registered texture file.
     */
    [[nodiscard]] uint registerTextureImage(const std::string &texture_file);

    /**
     * \brief Registers a texture image with the visualizer and returns its unique texture ID.
     *
     * \param[in] texture_data The raw texture image data, expected in a flattened format with 4 components per pixel (RGBA).
     * \param[in] image_resolution The resolution of the image as a 2D integer vector (width and height).
     * \return A unique texture ID for the registered texture image.
     * \note This will always create a new texture for this data, even if the data is the same as a previously registered texture.
     */
    [[nodiscard]] uint registerTextureImage(const std::vector<unsigned char> &texture_data, const helios::uint2 &image_resolution);

    /**
     * \brief Registers a transparency mask for a given texture file.
     *
     * \param[in] texture_file The file path of the texture to register the transparency mask for.
     * \return The unique identifier (texture ID) for the registered texture.
     */
    [[nodiscard]] uint registerTextureTransparencyMask(const std::string &texture_file);

    /**
     * \brief Registers a texture glyph with the visualizer and assigns it a unique texture ID.
     *
     * \param[in] glyph Pointer to the glyph to be registered as a texture
     * \return Unique texture ID assigned to the registered glyph
     */
    [[nodiscard]] uint registerTextureGlyph(const Glyph *glyph);

    /**
     * \brief Retrieves the resolution of a texture.
     *
     * \param[in] textureID Identifier of the texture whose resolution is requested.
     * \return The resolution of the texture as an int2 structure, where the first element is the width and the second element is the height.
     */
    [[nodiscard]] helios::uint2 getTextureResolution(uint textureID) const;

    //~~~~~~~~~~~~~~~~ Primitives ~~~~~~~~~~~~~~~~~~~~//

    std::string colorPrimitivesByObjectData, colorPrimitivesByData;
    std::map<uint, uint> colorPrimitives_UUIDs, colorPrimitives_objIDs;

    std::vector<uint> contextUUIDs_build;

    std::vector<float> depth_buffer_data;

    void getViewKeystrokes(helios::vec3 &eye, helios::vec3 &center);

    /**
     * \brief Adds a colorbar to the visualization by specifying its center position.
     *
     * \param[in] title The text to be displayed as the title of the colorbar.
     * \param[in] size The size of the colorbar, where x represents the width, and y represents the height.
     * \param[in] center The position in 3D space representing the center of the colorbar.
     * \param[in] font_color The color of the font to be used for the title and ticks.
     * \param[in] colormap The colormap defining the gradient and range of the colorbar.
     * \return A vector of unique identifiers for the graphical elements created for the colorbar.
     */
    std::vector<size_t> addColorbarByCenter(const char *title, const helios::vec2 &size, const helios::vec3 &center, const helios::RGBcolor &font_color, const Colormap &colormap);

    //! Forget every cached identifier of geometry the visualizer manages internally
    /**
     * Call immediately after clearing all geometry. The watermark, background rectangle, background sky, coordinate axes, navigation gizmo and colorbar each cache the identifiers of the geometry they
     * created, and clearing the geometry destroys those identifiers without resetting the caches. Deleting by a stale identifier afterwards indexes GeometryHandler's UUID_map with at() on a key that is
     * no longer there, which throws.
     */
    void resetCachedGeometryIDs();

    //! Clear existing geometry and add the quad that displays an image, without entering the render loop
    /**
     * This is the shared body of \ref displayImage() and \ref displayImageWithBoundingBoxes(): everything those two do apart from plotting. The extent is returned so that overlay geometry can be positioned
     * against the displayed image rather than against the window, which differ whenever the image and window aspect ratios do not match.
     *
     * \param[in] pixel_data Pixel data of the image, of length 4*width_pixels*height_pixels.
     * \param[in] width_pixels Width of the image in pixels.
     * \param[in] height_pixels Height of the image in pixels.
     * \return Extent of the image quad in window-normalized coordinates, ordered as x_min, y_min, x_max, y_max.
     */
    helios::vec4 buildImageDisplayGeometry(const std::vector<unsigned char> &pixel_data, uint width_pixels, uint height_pixels);

    //! Add outline, label chip and label text geometry for a set of bounding boxes drawn over a displayed image
    /**
     * \param[in] bounding_boxes Boxes in normalized image coordinates, measured from the top-left corner of the image.
     * \param[in] class_names Map from class ID to the name displayed on the label. If this is empty, boxes are labeled with their numeric class ID. If it is not empty, a box whose class ID it does not contain is an error, because that means the annotation file and the class name file do not correspond.
     * \param[in] image_extent Extent of the displayed image quad in window-normalized coordinates, as returned by \ref buildImageDisplayGeometry().
     * \param[in] line_width Width of the box outlines in screen pixels.
     * \param[in] fontsize Size of the class label font in points.
     * \return Identifiers of every geometry element added, per box in input order: the four outline lines, then the label chip, then one rectangle per glyph of the label.
     */
    std::vector<size_t> addBoundingBoxOverlay(const std::vector<BoundingBox> &bounding_boxes, const std::map<uint, std::string> &class_names, const helios::vec4 &image_extent, float line_width, uint fontsize);

    //! Add fill, outline, label chip and label text geometry for a set of segmentation masks drawn over a displayed image
    /**
     * \param[in] masks Masks whose polygon vertices are in absolute pixel coordinates measured from the top-left corner of the image.
     * \param[in] image_extent Extent of the displayed image quad in window-normalized coordinates, as returned by \ref buildImageDisplayGeometry().
     * \param[in] fill_opacity Opacity of the translucent polygon fill, between 0 and 1. No fill geometry is added when this is 0.
     * \param[in] line_width Width of the mask outlines in screen pixels.
     * \param[in] fontsize Size of the class label font in points.
     * \param[in] show_labels Whether to add the label chip and its text. When false, neither is added and a mask contributes only its fill and outline.
     * \return Identifiers of every geometry element added, per mask in input order: the fill runs, then the outline lines, then the label chip, then one rectangle per glyph of the label.
     * \note The fill is emitted as one rectangle per horizontal run of covered pixels, so its element count scales with the height of the mask rather than with its vertex count.
     */
    std::vector<size_t> addSegmentationMaskOverlay(const std::vector<SegmentationMask> &masks, const helios::vec4 &image_extent, float fill_opacity, float line_width, uint fontsize, bool show_labels);

    void updateDepthBuffer();

    //! Width of the display window in screen coordinates
    uint Wdisplay;
    //! Height of the display window in screen coordinates
    uint Hdisplay;

    //! Width of the display window in pixels
    uint Wframebuffer;
    //! Height of the display window in pixels
    uint Hframebuffer;

    //! Ratio of framebuffer pixels to window screen coordinates
    /**
     * On a high-DPI (Retina) display the framebuffer is larger than the window in screen
     * coordinates, typically by a factor of two per axis. Content rasterized on the CPU at
     * screen-coordinate resolution and then drawn into the framebuffer is magnified by this
     * factor, so text glyphs must be rasterized at framebuffer resolution to appear sharp.
     * \return Scale factor, or 1 when the framebuffer matches the window (including headless mode).
     */
    [[nodiscard]] float getDPIScale() const;

    //! Resolution of each shadow cascade
    helios::uint2 shadow_buffer_size;

    //! Number of shadow cascades, each covering a successively more distant depth range of the view
    /** Must match SHADOW_CASCADE_COUNT in shaders/primaryShader.frag. */
    static constexpr int shadow_cascade_count = 4;

    //! Per-cascade light view-projection matrices used to render the shadow pass
    std::array<glm::mat4, shadow_cascade_count> shadow_cascade_light_matrices{};

    //! Per-cascade matrices taking world coordinates to shadow-map texture coordinates and depth
    std::array<glm::mat4, shadow_cascade_count> shadow_cascade_lookup_matrices{};

    //! Per-cascade far boundary, as distance along the camera's viewing direction
    /** All zero when no shadow-casting geometry exists, which makes every fragment unshadowed. */
    std::array<float, shadow_cascade_count> shadow_cascade_far_depths{};

    //! Per-cascade world-space width of one shadow-map texel
    std::array<float, shadow_cascade_count> shadow_cascade_texel_sizes{};

    //! Set when geometry changes, so the bounds of shadow-casting geometry are recomputed on the next shadow pass
    bool shadow_caster_bounds_dirty = true;

    //! Bounds of geometry that can cast shadows (Cartesian, non-sky), cached between geometry changes
    helios::vec3 shadow_caster_bounds_min;
    helios::vec3 shadow_caster_bounds_max;

    //! False when no geometry can cast shadows, in which case the cascades are left empty
    bool shadow_caster_bounds_valid = false;

    uint frame_counter;

    //! Track whether buffers have been swapped since last render
    bool buffers_swapped_since_render;

    //! Handle to the GUI window
    /** \note This will be recast to have type GLFWwindow*.  This has to be done in order to keep library-dependent variables out of the header. */
    void *window;

    //! EGL display handle when the context came from createEGLContext(), null otherwise
    void *egl_display;

    //! EGL context handle when the context came from createEGLContext(), null otherwise
    /**
     * Non-null exactly when rendering through EGL. Where `window` distinguishes "has a GLFW
     * window", this distinguishes "has a current OpenGL context at all", which is what GL resource
     * cleanup has to test.
     */
    void *egl_context;

    //! (x,y,z) coordinates of location where the camera is looking
    helios::vec3 camera_lookat_center;

    //! (x,y,z) coordinates of the camera (a.k.a. the 'eye' location)
    helios::vec3 camera_eye_location;

    //! Minimum allowable distance from the camera eye location to the lookat location
    float minimum_view_radius;

    //! Handle to the OpenGL shader (primary)
    Shader primaryShader;

    //! Handle to the OpenGL shader (depth buffer for shadows)
    Shader depthShader;

    //! Handle to the OpenGL shader used by the annotation pass (visible primitive and depth per pixel)
    Shader annotationShader;

    //! Handle to the OpenGL shader for wide lines (uses geometry shader)
    Shader lineShader;

    //! Handle to the OpenGL shader that draws the shadow maps of the light sources
    Shader lightSourceShadowShader;

    //! Handle to the OpenGL shader that draws the depth of the opaque surfaces ahead of the color pass
    Shader depthPrepassShader;

    Shader *currentShader;

    uint framebufferID = 0;
    uint depthTexture = 0;

    //! 1x1x1 depth texture array bound to the shadow-map sampler while no shadow map exists
    /** The primary and line shaders always declare `shadowMap` as a sampler2DArrayShadow, and a sampler
        must have a complete texture bound on every draw call even when the shader never reads
        it. Shadowed lighting is off by default and the real shadow map is allocated lazily by
        \ref createShadowFramebuffer(), so binding \ref depthTexture unconditionally would
        leave texture 0 -- an incomplete texture -- attached to the sampler for the whole of an
        unshadowed render. The placeholder holds a depth of 1 (the far plane), so a lookup
        against it can never darken a fragment. */
    uint shadow_map_placeholder_texture = 0;

    // Separate framebuffer/texture for updateDepthBuffer(), which renders a camera-space
    // depth map at the window resolution rather than the shadow map's own resolution.
    uint depthbufferFramebufferID = 0;
    uint depthbufferTexture = 0;

    //! Framebuffer that the annotation pass renders into
    /*! Single-sampled regardless of the anti-aliasing the Visualizer was created with, because a
        blended edge sample would name a primitive that is not there. It carries an integer
        attachment identifying the visible primitive and a float attachment holding its depth. */
    uint annotationFramebufferID = 0;
    //! Integer color attachment of the annotation framebuffer: geometry type index + 1 and face index
    uint annotationIndexTexture = 0;
    //! Float color attachment of the annotation framebuffer: distance along the viewing direction
    uint annotationDepthTexture = 0;
    //! Depth renderbuffer of the annotation framebuffer, used only for hidden-surface removal
    uint annotationDepthRenderbuffer = 0;
    //! Dimensions the annotation framebuffer attachments are currently allocated at
    uint annotation_buffer_width = 0, annotation_buffer_height = 0;

    //! Bring everything a render draws from up to date, without rendering
    /**
     * Culls points, fits the default camera to the scene if no camera was set, updates the colorbar, watermark and navigation gizmo, and uploads changed geometry to the GPU. Shared by the colour render
     * (plotUpdate_private()) and the annotation pass, so that both describe the same view.
     */
    void prepareFrameGeometry();

    //! Render the annotation pass for the current camera and read back its buffers
    /**
     * Uploads changed geometry and settles the default camera first (see prepareFrameGeometry()), so that the buffers describe the same view as a saved image whichever of the two is requested first. The colour frame is not rendered.
     *
     * \param[out] pixel_UUIDs UUID of the Context primitive visible in each pixel plus one, or zero where none is visible. Row-major with row 0 at the top of the image.
     * \param[out] pixel_depth Distance in world units from the camera to the visible surface along the viewing direction, or -1 where nothing is visible. Same layout as pixel_UUIDs.
     * \param[out] width_pixels Width of the buffers in pixels, which is the framebuffer width, or the window width if \p pixel_window is given.
     * \param[out] height_pixels Height of the buffers in pixels, which is the framebuffer height, or the window height if \p pixel_window is given.
     * \param[in] pixel_window [optional] Rectangle of the image to render and read back, in pixels from the top-left corner of the image; null for the whole image. Raises an error if it does not lie within the framebuffer.
     * \param[in] caller [optional] Name of the public method, for error messages.
     */
    void renderAnnotationBuffers(std::vector<uint> &pixel_UUIDs, std::vector<float> &pixel_depth, uint &width_pixels, uint &height_pixels, const helios::int4 *pixel_window = nullptr,
                                 const char *caller = "Visualizer::renderAnnotationBuffers");

    //! Describe the current view for the path tracer: its camera and the Context primitives drawn, with their appearance
    /**
     * Brings the Context geometry up to date and settles the default camera as rendering does (see prepareFrameGeometry()), so that
     * the description matches an image saved by printWindow(). Only visible Context primitives are listed, each once (a voxel's six
     * faces are one primitive). Geometry added directly to the Visualizer in 3D (rectangles, triangles, points, lines) cannot be traced,
     * and is counted; overlays drawn in window coordinates (colorbar, watermark, text, navigation gizmo) and the sky dome are neither
     * listed nor counted.
     *
     * \param[out] camera Camera of the current view, at the framebuffer resolution.
     * \param[out] primitives Visible Context primitives with their displayed color and whether their texture colors them.
     * \param[out] skipped_geometry_count Number of visible 3D geometry elements that were added directly to the Visualizer and are not traced.
     */
    void preparePathTracerView(helios::PathTracerCamera &camera, std::vector<helios::PathTracerPrimitive> &primitives, size_t &skipped_geometry_count);

    //! Render the current geometry with the primary shader into the frame buffer (offscreen when headless, else the back buffer) over a transparent background, after uploading pending buffer changes
    void renderOnTransparentBackground();

    //! Draw the overlays (window-normalized geometry such as the colorbar, text and watermark, without the background and the navigation gizmo) alone over a transparent background and read them back
    /**
     * \return Each pixel's color, premultiplied by its alpha, and alpha, row 0 at the top; empty if there are no overlays to draw. The 3D scene and the
     * background are hidden for the pass and shown again afterward.
     */
    std::vector<helios::RGBAcolor> renderOverlayLayer();

    //! Check that a Context has been given to the Visualizer and return it, for the methods that annotate Context primitives
    [[nodiscard]] helios::Context *getContextForAnnotation(const std::string &caller) const;

    // Offscreen rendering support
    uint offscreenFramebufferID = 0;
    uint offscreenColorTexture = 0;
    uint offscreenDepthTexture = 0;

    //! Multisampled framebuffer that headless rendering draws into, resolved into offscreenFramebufferID
    /**
     * Windowed rendering gets anti-aliasing from the GLFW window's own multisampled default
     * framebuffer, but the offscreen framebuffer used in headless mode is single-sampled. These
     * attachments give headless rendering the same anti-aliasing: geometry is drawn into the
     * multisampled framebuffer and blit-resolved into the single-sampled color texture before
     * readback. Zero when anti-aliasing is disabled, in which case rendering targets
     * offscreenFramebufferID directly.
     */
    uint offscreenMultisampleFramebufferID = 0;
    uint offscreenMultisampleColorBuffer = 0;
    uint offscreenMultisampleDepthBuffer = 0;

    //! Number of anti-aliasing samples requested at construction
    int antialiasing_sample_count = 0;

    //! Resolve the multisampled headless framebuffer into the single-sampled color texture
    /**
     * Does nothing when headless multisampling is not active. Must be called after all rendering for
     * a frame is complete and before the color texture is read back or sampled.
     */
    void resolveOffscreenMultisampleFramebuffer() const;

public:
    //! Query whether headless rendering is using a multisampled framebuffer
    /**
     * True when anti-aliasing was requested, the Visualizer is headless, and the driver provided the
     * multisampled attachments. False when anti-aliasing is off or the driver refused them, in which
     * case headless images are rendered without anti-aliasing.
     */
    [[nodiscard]] bool isHeadlessMultisamplingActive() const;

private:

    //! Lighting model for Context object primitives (default is LIGHTING_NONE)
    LightingModel primaryLightingModel;

    float lightintensity = 1.f;

    //! Multiplier applied to vertex-interpolated primitive colors in the fragment shader.
    //! 1.5 by default to brighten ordinary renders; set to 1 by enableExactColorMode() so that
    //! colors survive a Context -> framebuffer round trip unchanged.
    float colorboost = 1.5f;

    //! Whether the linear-light pipeline (sRGB decode, tone map, sRGB encode) is active
    bool linear_pipeline_enabled = true;

    //! Exposure multiplier applied in linear light before tone mapping
    float exposure = 1.f;

    //! Phong material parameters used to shade Context primitives
    PhongMaterial phong_material;

    //! Sky color for the hemispheric ambient term
    helios::RGBcolor ambient_sky_color = helios::make_RGBcolor(0.5f, 0.6f, 0.75f);

    //! Ground-bounce color for the hemispheric ambient term
    helios::RGBcolor ambient_ground_color = helios::make_RGBcolor(0.35f, 0.3f, 0.22f);

    //! Whether fragments are shaded with interpolated per-vertex normals rather than face normals
    bool smooth_shading_enabled = true;

    //! Whether the depth of the opaque surfaces is drawn ahead of the color pass when a lighting model is active
    bool depth_prepass_enabled = true;

    //! Times the depth pre-pass has been drawn since construction, which tests use to see when it is
    mutable size_t depth_prepass_count = 0;

    //! Resolve per-material Phong parameters into the packed GPU table
    /**
     * Walks only the distinct material IDs actually referenced by the geometry, reads each one's
     * Phong material data once, and packs the result into \ref phong_material_table_buffer. The
     * returned map assigns each material ID a dense index into that table; a material that
     * specifies no Phong data is absent from the map and its primitives keep an index of -1,
     * meaning they fall back to the global Phong material.
     *
     * This runs once per geometry build over the handful of materials in the scene, rather than
     * once per primitive, so the string-keyed material data lookups never enter the hot loop.
     *
     * \param[in] context Pointer to the Context whose materials are to be resolved.
     * \param[in] referenced_material_IDs Distinct material IDs used by the geometry being built.
     * \return Map from material ID to its dense index in the packed table.
     */
    std::unordered_map<uint, int> buildPhongMaterialTable(const helios::Context *context, const std::set<uint> &referenced_material_IDs);

    //! Upload the per-material normal-map layer table, which has one entry per entry of the Phong material table
    /**
     * \param[in] table Normal-map layer of each material in the Phong material table, or -1 for a material without a map. An empty table uploads one unused entry.
     */
    void uploadNormalMapMaterialTable(std::vector<GLfloat> table);

    //! Upload the packed Phong material table to its texture buffer
    /**
     * Creates the buffer and texture on the first call. An empty table is padded to one unused
     * entry, because a zero-size buffer is not a valid texture buffer source and would leave the
     * `phongMaterialTable` sampler incomplete on every draw call.
     *
     * \param[in] table Packed table of (ambient, diffuse, specular_roughness, specular_n) quadruples.
     */
    void uploadPhongMaterialTable(std::vector<GLfloat> table);

    //! Resolve per-material Phong parameters and stamp the resulting table index onto each primitive
    /**
     * Called at every exit of \ref buildContextGeometry_private(), including the early return taken
     * when no primitive changed: material data can change without marking any primitive dirty, because
     * \ref helios::Context::setMaterialData() does not touch the primitives that reference the
     * material.
     *
     * Collecting the materials in use walks every displayed primitive, so it is skipped when nothing it
     * depends on can have changed: the global Phong material was not set (\ref setPhongMaterial()), no
     * material changed (\ref helios::Context::getMaterialRevision()), no
     * geometry was added or deleted (\ref GeometryHandler::getLayoutRevision()), and no primitive modified
     * since the last build uses a different material than it did. A primitive that only moved or changed color
     * keeps the index it was given. The per-primitive reassignment is skipped as well when the resolved
     * Phong data is unchanged.
     *
     * \param[in] modified_context_UUIDs Context primitives the calling build found modified, including those it did not rebuild
     * because their drawn appearance was unchanged
     */
    void updatePhongMaterialIndices(const std::vector<uint> &modified_context_UUIDs);

    //! Material of each displayed Context primitive when the indices were last assigned
    std::unordered_map<uint, uint> phong_material_of;

    //! Context material revision and geometry layout revision when the indices were last assigned
    uint64_t phong_material_revision_seen = 0;
    size_t phong_layout_revision_seen = 0;

    //! Set by setPhongMaterial(): the per-material table inherits unset parameters from the global material, so it must be rebuilt
    bool phong_global_material_changed = false;

    //! This Visualizer's mark for helios::Context::getModifiedUUIDs(): 0 means the next build takes every primitive
    uint64_t context_modification_mark = 0;

    //! Whether \ref prepareContextGeometry() has done the work of the next \ref plotUpdate()
    bool context_geometry_prepared = false;

    //! Context geometry revision when \ref prepareContextGeometry() was called
    uint64_t prepared_context_geometry_revision = 0;

    //! Fingerprint of the Phong material data resolved into the packed table on the last build
    /**
     * Used to skip the whole per-material resolve and per-primitive index assignment when no Phong
     * material data has changed since the previous build, which is the overwhelmingly common case.
     * Rebuilding the table is cheap, but reassigning indices walks every displayed primitive, so it
     * must not run on every frame of an interactive session.
     */
    std::vector<float> phong_material_fingerprint;

    //! Whether the per-primitive Phong material indices have ever been assigned
    bool phong_material_indices_assigned = false;

    bool isWatermarkVisible;

    //! UUID associated with the watermark rectangle
    //! Add a textured rectangle whose texture alpha is blended rather than thresholded
    /**
     * Used for image overlays such as the watermark. The usual textured-rectangle path tests the
     * texture's alpha against a fixed threshold, which is what produces the cutout of an
     * alpha-masked leaf or bark texture but discards the partially-transparent edge pixels of an
     * image that is genuinely antialiased, leaving a jagged boundary.
     * \param[in] center (x,y,z) location of the rectangle center
     * \param[in] size Width and height of the rectangle
     * \param[in] rotation Spherical rotation angle
     * \param[in] texture_file Path to the image file
     * \param[in] coordFlag Coordinate system used for the spatial coordinates
     * \return Unique identifier for the rectangle geometry
     */
    size_t addAlphaBlendedRectangleByCenter(const helios::vec3 &center, const helios::vec2 &size, const helios::SphericalCoord &rotation, const char *texture_file, CoordinateSystem coordFlag);

    size_t watermark_ID;


    //! Color of the window background
    helios::RGBcolor backgroundColor;

    //! Flag indicating whether background is transparent (uses checkerboard texture for display, alpha transparency for PNG output)
    bool background_is_transparent;

    //! Track whether watermark was visible before transparent background was enabled (to restore it when switching back to solid color)
    bool watermark_was_visible_before_transparent;

    //! Track whether navigation gizmo was enabled before displaying an image (to restore it when building geometry)
    bool navigation_gizmo_was_enabled_before_image_display;

    //! UUID associated with the background rectangle (used for gradient, transparent checkerboard, or custom image backgrounds)
    size_t background_rectangle_ID;
    std::vector<size_t> background_sky_IDs;

    //! Unit vector pointing from the scene toward the light source
    helios::vec3 light_direction;

    //! Color of the directional light, which tints its diffuse and specular shading but not the ambient light
    helios::RGBcolor light_color = helios::make_RGBcolor(1.f, 0.9f, 0.8f);

    //! Sphere, rectangle or disk light source
    struct LightSource {
        LightSourceType type = LIGHT_SOURCE_SPHERE;
        //! Position of the center
        helios::vec3 position;
        //! Rotation in radians about the x-, y- and then z-axis, for a rectangle or disk
        helios::vec3 rotation;
        //! Full lengths along the local x- and y-axis, for a rectangle
        helios::vec2 size;
        //! Radius, for a sphere or disk
        float radius = 0.f;
        helios::RGBcolor color = helios::make_RGBcolor(1.f, 1.f, 1.f);
        //! Scale of the radiance of the surface of the source
        float intensity = 1.f;
        //! Whether the source is on. One that is off is left out of the shading and has no shadow map drawn for it.
        bool enabled = true;
        //! Whether the source casts shadows when the lighting model is LIGHTING_PHONG_SHADOWED
        bool casts_shadows = true;

        //! A number that changes whenever the position, orientation or size of the source changes, any of which changes its shadow map
        size_t shape_revision = 0;

        //! Which run of six layers of the light source shadow texture holds the shadow map of this source, or -1 if it has none
        int shadow_slot = -1;
        //! False until the shadow map has been drawn into the slot
        bool shadow_map_drawn = false;
        //! The states of the source, the shadow-casting geometry and the textures that the shadow map was drawn from
        size_t shadow_map_shape_revision = 0;
        size_t shadow_map_caster_revision = 0;
        size_t shadow_map_texture_revision = 0;
        //! Distance that a stored depth of 1 stands for in the shadow map, which is just beyond the farthest geometry that casts shadows. Zero when there
        //! was no such geometry, and so nothing to draw.
        float shadow_map_far_distance = 0.f;
    };

    //! Largest number of light sources that can exist at once, on or off. Must match MAX_LIGHT_SOURCES in shaders/primaryShader.frag.
    static constexpr uint max_light_sources = 25;

    //! Light sources by identifier
    std::map<uint, LightSource> light_sources;

    //! Identifier given to the next light source added. Identifiers are never reused.
    uint next_light_source_ID = 0;

    //! Side length in texels of each face of the shadow maps of the light sources
    uint light_source_shadow_resolution = 1024;

    //! Framebuffer the shadow maps of the light sources are drawn into
    uint light_source_shadow_framebuffer = 0;

    //! Depth texture array holding the shadow maps of the light sources, six layers for each. Zero until a light source first casts a shadow.
    /**
     * Each layer is one face of a cube around the light source, and holds the distance from the center of the source to the nearest geometry in that
     * direction, as a fraction of LightSource::shadow_map_far_distance.
     */
    uint light_source_shadow_texture = 0;

    //! Sampler through which the light source shadow texture is read as plain depths, without the depth comparison it is otherwise read with
    /**
     * Bound to texture unit 15 for the life of the Visualizer, where the `lightSourceShadowDepth` sampler of the fragment shader reads the same texture that
     * its `lightSourceShadowMap` sampler reads with comparison on unit 14.
     */
    uint light_source_shadow_depth_sampler = 0;

    //! Number of light sources the light source shadow texture has room for, and the resolution it was created with
    uint light_source_shadow_slot_count = 0;
    uint light_source_shadow_texture_resolution = 0;

    //! Number of cube faces drawn into the shadow maps of the light sources since construction, which tests use to see when the maps are redrawn
    size_t light_source_shadow_faces_drawn = 0;

    //! A number that changes whenever the textures on the GPU are replaced, since a texture can mask out part of the geometry that casts shadows
    size_t texture_revision = 0;

    //! Add a light source after checking that there is room for it
    /**
     * \param[in] light_source Light source to add, already validated.
     * \param[in] caller Name of the public method, for the error message.
     * \return Identifier of the new light source.
     */
    uint addLightSource(const LightSource &light_source, const char *caller);

    //! Look up a light source, raising an error that names the caller if it does not exist
    [[nodiscard]] const LightSource &getLightSource(uint light_ID, const char *caller) const;

    //! Look up a light source to modify, raising an error that names the caller if it does not exist
    [[nodiscard]] LightSource &getLightSource(uint light_ID, const char *caller);

    //! Linear radiance of the uniform sky of path-traced renders, (r, g, b) in (x, y, z)
    helios::vec3 path_trace_sky_radiance = helios::make_vec3(1, 1, 1);
    //! Whether the sun lights path-traced renders
    bool path_trace_sun_enabled = false;
    //! Linear irradiance of the sun on a surface facing it, (r, g, b) in (x, y, z)
    helios::vec3 path_trace_sun_irradiance = helios::make_vec3(0, 0, 0);
    //! Angular diameter of the sun disc in degrees
    float path_trace_sun_angular_diameter = 0.545f;
    //! Whether path-traced renders are lit by the physical sky rather than the uniform one
    bool path_trace_sky_is_nishita = false;
    //! Settings of the physical sky of path-traced renders
    PathTraceNishitaSky path_trace_nishita_sky;
    //! Tracer and physical sky kept from one path-traced render to the next (src/PathTracerCache.h); null before the first
    std::unique_ptr<helios::PathTracerCache> path_tracer_cache;

    //! Vector containing UUIDs of the coordinate axes
    std::vector<size_t> coordinate_axes_IDs;

    //! Flag indicating whether navigation gizmo is enabled
    bool navigation_gizmo_enabled;

    //! Previous camera eye location for change detection
    helios::vec3 previous_camera_eye_location;

    //! Previous camera lookat center for change detection
    helios::vec3 previous_camera_lookat_center;

    //! Vector containing UUIDs of the navigation gizmo geometry
    std::vector<size_t> navigation_gizmo_IDs;

    //! Index of currently hovered navigation gizmo bubble (-1 = no hover, 0 = X, 1 = Y, 2 = Z)
    int hovered_gizmo_bubble;

    //! Flag indicating whether colorbar is enabled
    /** colorbar_flag=0 means the colorbar is off and no enable/disable functions have been called, colorbar_flag=1 means the colorbar is off and disableColorbar() was explicitly called and thus the colorbar should remain off, colorbar_flag=2 means
     * the colorbar is on. */
    uint colorbar_flag;

    //! Title of the colorbar
    std::string colorbar_title;

    //! Fontsize of colorbar text
    uint colorbar_fontsize;

    //! Width of points (if applicable) in pixels
    float point_width;

    //! Point cloud culling settings
    bool point_culling_enabled;
    size_t point_culling_threshold;
    float point_max_render_distance;
    float point_lod_factor;

    //! Whether point culling leaves each point out, by the point's slot in the geometry handler. Empty when points are not being culled.
    /**
     * Culling decides which points are drawn and at what size, and leaves the points themselves alone. Writing the decision into the geometry instead marked every point as changed, so that all of them were
     * uploaded to the GPU again on every update, even of a view that had not changed.
     */
    std::vector<char> point_is_culled;

    //! Size each point is drawn with, by the point's slot, which is larger than the size it was added with if it is far away. Empty when points are not being culled.
    std::vector<float> point_drawn_size;

    //! Everything that the outcome of point culling depends on
    struct PointCullingInputs {
        glm::mat4 view_projection = glm::mat4(0.f);
        helios::vec3 camera_position;
        float max_render_distance = 0.f;
        float lod_factor = 0.f;
        size_t geometry_revision = 0;

        bool operator==(const PointCullingInputs &other) const {
            return view_projection == other.view_projection && camera_position == other.camera_position && max_render_distance == other.max_render_distance && lod_factor == other.lod_factor && geometry_revision == other.geometry_revision;
        }
    };

    //! What the points were last culled for. Meaningful only while \ref point_is_culled is not empty.
    PointCullingInputs point_culling_inputs;

    //! Advanced whenever the outcome of point culling changes
    size_t point_culling_revision = 0;

    //! The lines or points to draw, gathered by size, since the size is set once for a whole draw call
    struct SizedDrawList {
        //! Elements of one size that are drawn with one call
        struct Group {
            float size;
            //! First vertex, or first entry of the index buffer if the list is indexed
            size_t first;
            //! Number of vertices
            size_t count;
        };
        std::vector<Group> groups;
        //! Whether the groups pick their elements out of the vertex buffers through the index buffer
        bool indexed = false;
        uint index_buffer = 0;
        //! Whether the list has been built, and what it was built for
        bool valid = false;
        size_t geometry_revision = 0;
        size_t culling_revision = 0;
    };
    mutable SizedDrawList line_draw_list;
    mutable SizedDrawList point_draw_list;

    //! Draw calls issued for lines and points since construction. Kept so a test can check that they are not drawn one at a time.
    mutable size_t sized_draw_call_count = 0;

    //! Bring a list of lines or points to draw up to date with the geometry and the outcome of point culling
    void updateSizedDrawList(GeometryHandler::VisualizerGeometryType geometry_type, SizedDrawList &list) const;

    //! Draw all lines or all points, with one call for each different size
    /**
     * The vertex array and textures of the geometry type must be bound.
     * \param[in] geometry_type GEOMETRY_TYPE_LINE or GEOMETRY_TYPE_POINT.
     * \param[in] set_size Sets the size that the following draw call uses.
     */
    void drawSizedElements(GeometryHandler::VisualizerGeometryType geometry_type, const std::function<void(float)> &set_size) const;

    //! Point cloud performance metrics
    mutable size_t points_total_count;
    mutable size_t points_rendered_count;
    mutable float last_culling_time_ms;

    //! Color of colorbar text
    helios::RGBcolor colorbar_fontcolor;

    //! Position of colorbar center in normalized window coordinates
    helios::vec3 colorbar_position;

    //! x- and y- dimensions of colorbar in normalized window coordinates
    helios::vec2 colorbar_size;

    //! Intended aspect ratio (width/height) of the colorbar for maintaining proportions across window sizes
    float colorbar_intended_aspect_ratio;

    //! UUIDs associated with the current colorbar geometry
    std::vector<size_t> colorbar_IDs;

    //! Buffer objects to hold per-vertex data
    std::vector<GLuint> face_index_buffer, vertex_buffer, uv_buffer, vertex_normal_buffer;

    //! Element buffer listing the vertices of the opaque rectangles, two triangles each, drawn in one call by render()
    mutable GLuint rectangle_element_buffer = 0;

    //! The indices last uploaded to rectangle_element_buffer, so that an unchanged list is not uploaded again
    mutable std::vector<GLuint> rectangle_element_indices_uploaded;
    //! Buffer objects to hold per-primitive data. We will use textures to hold this data.
    std::vector<GLuint> color_buffer, normal_buffer, texture_flag_buffer, texture_ID_buffer, coordinate_flag_buffer, sky_geometry_flag_buffer, hidden_flag_buffer, material_index_buffer;
    //! Texture objects to hold per-primitive data.
    std::vector<GLuint> color_texture_object, normal_texture_object, texture_flag_texture_object, texture_ID_texture_object, coordinate_flag_texture_object, sky_geometry_flag_texture_object, hidden_flag_texture_object, material_index_texture_object;

    //! Size in bytes each GPU buffer held when it was last uploaded, indexed [geometry type][buffer]
    /**
     * transferBufferData() reallocates a buffer only when its size has changed. Comparing against
     * this rather than querying the driver for GL_BUFFER_SIZE avoids a synchronous round trip per
     * buffer per geometry type on every call. A size of -1 marks a buffer that has never been
     * uploaded, which is distinct from one that is legitimately empty.
     */
    std::vector<std::array<GLsizeiptr, 12>> last_uploaded_buffer_sizes;

    //! Partial buffer uploads (glBufferSubData calls) the last transferBufferData() made for changed primitives
    /**
     * Each merged run of changed primitives in one buffer costs one call. Kept so a test can hold the
     * count to the number of runs rather than the number of primitives: one call per primitive per
     * buffer cost ~75 us each through Apple's OpenGL and dominated every frame after a plant moved.
     */
    size_t partial_uploads_last_transfer = 0;

    //! Walks of the Context made by buildContextGeometry_private() since construction
    /**
     * Each walk visits every primitive the Context reports as dirty, and Context dirty flags stay set
     * until the user clears them, so a walk costs time in proportion to the whole scene: about 14 ms
     * for 87000 triangles. Kept so a test can hold getPixelUUIDs() to one walk per call.
     */
    size_t context_geometry_walk_count = 0;

    //! Times the face-to-primitive lookup that decodes the annotation pass has been rebuilt
    /** Rebuilding it visits every displayed primitive; kept so a test can check it is reused while the layout is unchanged. */
    size_t annotation_face_lookup_build_count = 0;

    //! Times the colour frame has been rendered since construction
    /** Kept so a test can check that the annotation pass does not render the colour frame, which it does not draw from. */
    size_t color_frame_render_count = 0;

    //! Context primitives whose fingerprint the last buildContextGeometry_private() computed, i.e. that it examined for changes
    size_t context_primitives_examined_last_build = 0;

    //! Times updatePhongMaterialIndices() walked every displayed primitive
    size_t phong_material_walk_count = 0;

    //! Context UUID plus one of each face, per geometry type, as renderAnnotationBuffers() decodes them
    std::vector<std::vector<uint>> annotation_face_lookup;
    //! GeometryHandler::getLayoutRevision() when annotation_face_lookup was built
    size_t annotation_face_lookup_revision = 0;
    bool annotation_face_lookup_built = false;

    //! Buffer and texture holding the packed per-material Phong parameter table
    /** One RGBA32F texel per material: (ambient, diffuse, specular_roughness, specular_n). Primitives index
        into this by the integer in material_index_buffer, so the four Phong floats are stored once
        per material rather than once per primitive. */
    GLuint phong_material_table_buffer = 0;
    GLuint phong_material_table_texture = 0;

    //! Number of entries currently in the packed Phong material table
    GLint phong_material_table_size = 0;

    //! The packed Phong material table as it should be on the GPU
    std::vector<GLfloat> phong_material_table_data;

    //! The normal-map layer of each entry of the Phong material table, as it should be on the GPU
    std::vector<GLfloat> normal_map_material_table_data;

    //! Whether \ref phong_material_table_data or \ref normal_map_material_table_data differs from what is on the GPU. It is uploaded before the next draw rather than when it changes, because building Context geometry must not need OpenGL (see \ref prepareContextGeometry()).
    bool phong_material_table_upload_pending = false;

    //! Buffer and texture holding the normal-map layer of each entry of the Phong material table
    /** One R32F texel per material, the layer of \ref normal_map_array holding its map, or -1 for none. A material with a normal map is always given a Phong
        table entry (with the global Phong parameters if it has none of its own), so that its primitives have an index into this table. */
    GLuint normal_map_material_table_buffer = 0;
    GLuint normal_map_material_table_texture = 0;

    //! Texture array holding every normal map in use, one map per layer, as RG8 (x and y of the tangent-space normal mapped to [0,1]) with mipmaps
    /** Each map is resampled to fill its layer, so the shader samples it with the primitive's (u,v) directly and mipmaps never blend a map with empty texels. */
    GLuint normal_map_array = 0;

    //! Decoded normal maps in layer order, as last registered by buildPhongMaterialTable()
    std::vector<std::shared_ptr<const helios::NormalMapTexels>> normal_map_layers;

    //! Maps uploaded to \ref normal_map_array, so that an unchanged set is not uploaded again
    std::vector<std::shared_ptr<const helios::NormalMapTexels>> normal_map_layers_uploaded;

    //! Whether the shader applies normal maps (see enableNormalMaps())
    bool normal_maps_enabled = true;

    //! Rescaling factor for texture (u,v)'s for when the texture size is smaller than the maximum texture size
    GLuint uv_rescale_buffer;
    GLuint uv_rescale_texture_object;

    //! These are index values for drawing of rectangles as a TRIANGLE_FAN. This needs to be stored so that it does not need to be re-computed for each render loop.
    std::vector<GLint> rectangle_vertex_group_firsts;
    std::vector<GLint> rectangle_vertex_group_counts;

    //! Fit the shadow cascades to the current camera, light direction, and shadow-casting geometry
    /**
     * The view is split in depth between the camera's near plane and the farthest point of the
     * shadow-casting geometry's bounds that lies in view, using a blend of logarithmic and uniform splits. Each cascade's orthographic box
     * encloses the bounding sphere of its slice of the view, snapped to the shadow texel grid so that
     * shadows do not shimmer as the camera moves, and its depth range extends toward the light to
     * take in every shadow caster, including those outside the view.
     */
    void computeShadowCascades();

    //! Distance from the camera to its near clipping plane
    [[nodiscard]] float cameraNearPlane() const;

    void updatePerspectiveTransformation();

    //! Point cloud culling methods for performance optimization
    void updatePointCulling();
    //! Draw every point again
    void clearPointCulling();
    std::vector<glm::vec4> extractFrustumPlanes() const;

    glm::mat4 perspectiveTransformationMatrix;

    glm::mat4 cameraViewMatrix;
    glm::mat4 cameraProjectionMatrix;

    void updateCustomTransformation(const glm::mat4 &matrix);

    glm::mat4 customTransformationMatrix;

    //! Vertical field of view of the camera in degrees
    float camera_FOV;

    //! True once setCameraPosition() has been called, so the first build does not re-frame the view
    /**
     * The first build used to place the camera to fit the scene whenever the camera still held the
     * default position, judged by comparing coordinates. A camera deliberately set to that position,
     * (0,0,2) looking at the origin, was therefore moved without notice.
     */
    bool camera_position_set_by_user = false;

    //! World direction set by setCameraUpDirection(), used when camera_up_direction_set is true
    helios::vec3 camera_up_direction = helios::make_vec3(0, 0, 1);
    bool camera_up_direction_set = false;

    //! Principal point set by setCameraPrincipalPoint(), in framebuffer pixels from the top-left corner
    float camera_principal_column = 0.f;
    float camera_principal_row = 0.f;
    bool camera_principal_point_set = false;

    //! World up vector the view matrix is built from: the user's, or the automatic choice
    [[nodiscard]] glm::vec3 cameraUpVector() const;

    //! Offset of the principal point from the image centre in normalized device coordinates (x right, y up)
    [[nodiscard]] glm::vec2 principalPointOffsetNDC() const;

    bool build_all_context_geometry = false;

    //! UUIDs that have already been built into the geometry handler, each with a fingerprint of the Context state it was built from
    /**
     * Context dirty flags are sticky: Context::markGeometryClean() is the only thing that clears them, and it is the
     * user's call to make once every plug-in has processed the change. A plug-in must therefore not clear them itself,
     * or the other consumers of getDirtyUUIDs() (e.g. CollisionDetection) would silently miss updates.
     *
     * Without plug-in-local tracking, though, getDirtyUUIDs() keeps reporting every primitive in the scene on every
     * frame, and each one is re-uploaded to the GPU one primitive at a time. Recording what has already been built lets
     * buildContextGeometry_private() re-upload only genuinely new or changed primitives, which is what makes the
     * per-frame cost proportional to what actually changed rather than to the size of the scene.
     *
     * A sticky dirty flag cannot say whether a primitive changed again after it was uploaded, so the value stored here is
     * a fingerprint of everything the build reads from the primitive (see computeContextPrimitiveFingerprint()). A dirty
     * primitive whose fingerprint still matches is skipped; one whose fingerprint differs was modified in place - moved,
     * recolored, retextured, or given new color-by data - and is rebuilt.
     *
     * \sa buildContextGeometry_private(), computeContextPrimitiveFingerprint()
     */
    std::unordered_map<uint, uint64_t> contextUUIDs_uploaded;

    //! Fingerprint of the Context state of a primitive that determines what the geometry handler holds for it
    /**
     * Covers the transformation matrix, the RGBA color, the texture file and texture coordinates, the texture color override
     * flag, and - when coloring by primitive or object data - the data value that is mapped through the colormap.
     * \param[in] UUID Unique identifier of the Context primitive
     * \return Hash that changes whenever any of those inputs changes
     */
    [[nodiscard]] uint64_t computeContextPrimitiveFingerprint(uint UUID) const;

    //! Look up the data value used to color a primitive when coloring by primitive or object data
    /**
     * \param[in] UUID Unique identifier of the Context primitive
     * \param[out] value Data value that is mapped through the colormap for this primitive
     * \return true if the primitive is colored by data and a value was found, false otherwise
     */
    [[nodiscard]] bool getContextPrimitiveColorValue(uint UUID, float &value) const;

    //! Context primitives currently on display: live geometry uploaded from the Context whose primitive still exists
    [[nodiscard]] std::vector<uint> getDisplayedContextPrimitiveUUIDs() const;

    //! Flag the displayed faces of a Context primitive visible or invisible, without adding or removing geometry
    /**
     * Used to hide and show Context primitives: the faces keep their places in the buffers, so the geometry layout is unchanged.
     * Faces the primitive has not been given yet are left alone; a primitive shown for the first time is added by the build.
     * \param[in] UUID Context primitive UUID.
     * \param[in] visible True to draw the faces, false to hide them.
     * \return True if any face's flag changed.
     */
    bool setContextPrimitiveFacesVisible(uint UUID, bool visible);

    //! Set the automatic colorbar range to span the color-by data values of a set of primitives
    /**
     * \param[in] UUIDs Context primitives whose values the range must span; primitives not colored by data are ignored
     */
    void updateColorbarRangeFromData(const std::vector<uint> &UUIDs);

    //! Recolor the displayed Context geometry in place with the current color mapping, without re-adding it
    /**
     * \param[in] UUIDs_to_skip Context primitives to leave alone, such as those just built with the current mapping
     */
    void recolorContextGeometry(const std::unordered_set<uint> &UUIDs_to_skip);

    //! Whether a textured Context primitive is drawn in its own color masked by the texture's alpha, rather than from the texture
    /**
     * True for a primitive colored by data and for one whose Context material overrides the texture color.
     * \param[in] UUID Unique identifier of the Context primitive
     * \return true if the texture color is overridden
     */
    [[nodiscard]] bool isContextPrimitiveTextureColorOverridden(uint UUID) const;

    //! Colormap range the Context geometry was last built with, used to detect a range change that recolors every data-colored primitive
    helios::vec2 colorbar_range_last_build;

    bool primitiveColorsNeedUpdate;

    //! Number of Context primitives the most recent buildContextGeometry_private() added or re-added to the geometry handler
    size_t context_primitives_added_last_build = 0;

    //! Number of Context geometry elements the most recent buildContextGeometry_private() recolored in place without re-adding them
    size_t context_primitives_recolored_last_build = 0;

    //! Number of times buildContextGeometry_private() has walked the Context to settle which primitives are colored by data
    size_t color_primitive_set_refills = 0;

    //! Whether the data-colored set must be settled on the next build because the color source changed or was cleared
    bool color_primitive_set_stale = true;

    //! Context primitive count when the data-colored set was last settled, so that added primitives settle it again
    size_t color_primitive_set_primitive_count = 0;

    helios::Context *context;

    //! Function to actually update Context geometry (if needed), which is called by the visualizer before plotting
    void buildContextGeometry_private();

    //! plotUpdate(), optionally without walking the Context first
    /**
     * \param[in] hide_window As for plotUpdate().
     * \param[in] context_geometry_is_current True when the caller has just called buildContextGeometry_private() and changed
     * nothing since, so that the walk, which visits every dirty primitive of the Context, is not repeated.
     */
    void plotUpdate_private(bool hide_window, bool context_geometry_is_current);

    //! Update navigation gizmo geometry to match current camera orientation
    void updateNavigationGizmo();

    //! Update colorbar geometry to match current window aspect ratio
    void updateColorbar();

    //! Test if a normalized window coordinate hits a navigation gizmo bubble
    /**
     * \param[in] normalized_pos Position in normalized window coordinates (0-1)
     * \param[in] bubble_index Index of the bubble to test (0=X, 1=Y, 2=Z)
     * \return True if the position intersects with the bubble bounds
     */
    [[nodiscard]] bool testGizmoBubbleHit(const helios::vec2 &normalized_pos, int bubble_index) const;

    //! Reorient the camera to face along a specific axis
    /**
     * \param[in] axis_index Index of the axis (0=X, 1=Y, 2=Z)
     */
    void reorientCameraToAxis(int axis_index);

    //! Check if the camera position or orientation has changed since last update
    [[nodiscard]] bool cameraHasChanged() const;

    float colorbar_min;
    float colorbar_max;

    //! Whether the colorbar range was set explicitly by the user
    /**
     * Distinguishes an explicit range, including setColorbarRange(0, 0), from an unset one, which is auto-detected from the data.
     */
    bool colorbar_range_set = false;
    std::vector<float> colorbar_ticks;
    bool colorbar_integer_data;

    //! Current colormap used in visualization
    Colormap colormap_current;

    bool message_flag;

    //! Flag indicating whether the visualizer is running without an OpenGL window
    bool headless;

    GeometryHandler geometry_handler;

    GLuint texArray = 0;
    size_t texture_array_layers = 0;
    //! Dimensions each layer of the texture array is currently allocated at, in texels
    /**
     * Every layer of a texture array is the same size, so this is the size of the largest texture
     * in the manager rather than a fixed maximum. Allocating every layer at
     * \ref maximum_texture_size instead would give a 7x9-texel glyph a 2048x2048 RGBA8 layer, or
     * 16 MB to store roughly 250 bytes. It is tracked here because the array is immutable once
     * created, so a change in the required size forces the same reallocation a change in the layer
     * count does, and because the shader's UV rescale factors are relative to it.
     */
    helios::uint2 texture_array_layer_size = helios::make_uint2(0, 0);
    bool textures_dirty;

    //! Sampler applying linear filtering, bound only while drawing text glyphs
    /**
     * The texture array is shared by glyphs and image textures. Glyphs carry an antialiased
     * coverage mask that must be interpolated to look smooth, whereas image textures are
     * alpha-masked against a fixed threshold and are filtered with GL_NEAREST so that the
     * resulting cutout is not shifted. A sampler object overrides the texture object's own filter
     * state for the duration of a draw, which keeps the two cases separate.
     */
    GLuint glyph_sampler = 0;

    //! Sampler applying linear filtering, bound only while drawing the watermark
    /**
     * Shares its filter settings with \ref glyph_sampler but is bound from the opaque draw path
     * rather than the transparent one. Kept as a separate object so that the two uses can diverge
     * without disturbing each other.
     */
    GLuint image_sampler = 0;

    helios::uint2 maximum_texture_size;

    struct Texture {

        /**
         * \brief Constructs a Texture object and loads a texture from a given file.
         *
         * This constructor initializes the Texture object by loading texture data
         * from the specified file, setting up OpenGL texture properties, and ensuring
         * compatibility with rendering requirements. It supports loading .jpg, .jpeg,
         * and .png file formats and handles texture padding to align dimensions to
         * the next power of two.
         *
         * \param[in] texture_file Path to the texture file to be loaded.
         * \param[in] textureID Unique identifier for the texture in OpenGL.
         * \param[in] maximum_texture_size Maximum texture size supported by the system.
         * \param[in] loadalphaonly Indicates whether to load only the alpha channel
         *                          of the texture. If true, only the alpha channel
         *                          will be considered, otherwise all channels are loaded.
         */
        explicit Texture(const std::string &texture_file, uint textureID, const helios::uint2 &maximum_texture_size, bool loadalphaonly = false);

        /**
         * \brief Constructs a Texture object for a specific glyph and texture ID.
         *
         * This constructor initializes a texture object using the given glyph data
         * and assigns it a unique texture ID for OpenGL rendering. The glyph data
         * is used to define the texture resolution and fill the texture buffer.
         * Additional OpenGL texture properties are configured for rendering.
         *
         * \param[in] glyph_ptr Pointer to a Glyph object containing glyph data.
         * \param[in] textureID Unique identifier for the texture in OpenGL.
         * \param[in] maximum_texture_size Maximum texture size supported by the system.
         */
        explicit Texture(const Glyph *glyph_ptr, uint textureID, const helios::uint2 &maximum_texture_size);

        /**
         * \brief Constructs a Texture object using pixel data and additional parameters.
         *
         * This constructor initializes the texture object with the provided pixel data, texture ID, image resolution,
         * and maximum texture size. If the texture image exceeds the maximum allowable resolution, it is resized accordingly.
         *
         * \param[in] pixel_data The raw pixel data for the texture, represented as a vector of unsigned chars.
         * \param[in] textureID Unique identifier for the texture in OpenGL.
         * \param[in] image_resolution The resolution of the texture, specified as a 2D integer vector.
         * \param[in] maximum_texture_size The maximum allowable texture size, specified as a 2D integer vector.
         */
        explicit Texture(const std::vector<unsigned char> &pixel_data, uint textureID, const helios::uint2 &image_resolution, const helios::uint2 &maximum_texture_size);

        //! Path to the texture file to be loaded.
        std::string texture_file;
        //! Content-derived key identifying what this texture holds.
        /**
         * Two textures with the same key hold the same image, so a registration request whose key
         * matches an existing texture is answered with that texture's ID instead of adding another
         * one. For file-backed textures the key is the file path, distinguished by whether the file
         * was loaded as a full image or as an alpha-only mask, since those produce different data
         * from the same file. For glyphs and raw pixel data it is a digest of the pixel bytes,
         * which is what lets a rebuilt colorbar reuse the letter it already registered rather than
         * adding a texture array layer for every character of every frame.
         */
        std::string texture_key;
        //! Data structure representing a glyph object.
        Glyph glyph;
        //! Represents the resolution of a texture in 2D space.
        helios::uint2 texture_resolution;
        //! Unique identifier for the texture in OpenGL.
        uint textureID;
        //! Stores the raw texture data.
        std::vector<unsigned char> texture_data;
        //! Number of channels in the texture data.
        unsigned char num_channels;

        /**
         * \brief Resizes the texture to a new resolution.
         *
         * This function updates the texture resolution to the specified new resolution,
         * resampling the existing texture data to fit the new dimensions using bilinear interpolation.
         *
         * \param[in] new_image_resolution New resolution for the texture, specified as a 2D vector (width, height).
         */
        void resizeTexture(const helios::uint2 &new_image_resolution);
    };

    /**
     * \brief A mapping of texture IDs to Texture objects.
     *
     * This container is used to manage and access textures efficiently via their unique IDs.
     */
    std::unordered_map<uint, Texture> texture_manager;

    /**
     * \brief Maps a texture's content key to its ID in \ref texture_manager.
     *
     * Registration consults this map so that a texture already present is reused rather than
     * duplicated. Nothing is ever erased from \ref texture_manager - a texture's ID doubles as its
     * layer index in the GPU texture array, so IDs cannot be reused - and this map therefore needs
     * no invalidation.
     */
    std::unordered_map<std::string, uint> texture_key_to_ID;

    //! Values the colorbar geometry currently on screen was built from
    /**
     * updateColorbar() runs on every plotUpdate() and rebuilds the colorbar by deleting and re-adding
     * every chip, border, tick and character rectangle. Comparing against this lets an unchanged
     * colorbar be left alone, so that a static scene dirties no geometry between frames. It holds
     * exactly the values \ref addColorbarByCenter reads, alongside \ref colorbar_built_title for the
     * one that is not a float.
     */
    std::vector<float> colorbar_built_state;

    //! Title the colorbar geometry currently on screen was built from. \sa colorbar_built_state
    std::string colorbar_built_title;

    //! Whether the last rendered frame still reflects everything that would be drawn now
    /**
     * printWindow() renders before capturing, because the navigation gizmo is hidden for the capture
     * and because a caller may have handed the Visualizer a Context without ever calling
     * plotUpdate(), leaving no geometry built at all. When the previous render already produced the
     * frame that would be captured, that render is skipped. Anything that changes what would be
     * drawn clears this: a new Context, a geometry change, a camera move, or a change to the
     * overlays or the framebuffer size.
     */
    bool rendered_frame_is_current = false;

    //! Width the watermark rectangle currently on screen was built at
    /**
     * The watermark's size and position derive from this alone, so an unchanged width means
     * updateWatermark() would rebuild identical geometry. \sa colorbar_built_state
     */
    float watermark_built_width = 0.f;

    //! Look up an already-registered texture by its content key
    /**
     * \param[in] texture_key Content key as built by the \ref Texture constructors.
     * \param[in] expected_resolution Resolution the caller expects. A stored texture whose
     *            resolution differs is treated as a non-match, so that a digest collision costs a
     *            redundant layer rather than displaying the wrong image.
     * \param[out] textureID ID of the matching texture. Left untouched when there is no match.
     * \return True when a matching texture is already registered.
     */
    [[nodiscard]] bool findRegisteredTexture(const std::string &texture_key, const helios::uint2 &expected_resolution, uint &textureID) const;

    //! Add a texture to the manager, or return the ID of an identical one already registered
    /**
     * \param[in] candidate Texture to register, already constructed so that its content key and
     *            resolution reflect any border and size clamp its constructor applied.
     * \return ID of the registered texture, newly assigned or that of the existing match.
     */
    uint registerTexture(Texture &&candidate);

    friend struct Shader;
    friend struct Texture;

    //! Test-only accessor for private tick-generation helpers and colorbar state
    /**
     * Defined solely in plugins/visualizer/tests/selfTest.cpp. The tick helpers are private
     * because they are internal implementation details rather than user-facing API, but they are
     * pure functions that are worth unit testing directly.
     */
    friend class VisualizerTestHelper;
};

inline glm::vec3 glm_vec3(const helios::vec3 &v) {
    return {v.x, v.y, v.z};
}


int checkerrors();

//! Safe error checking that throws exceptions instead of using assert
void check_opengl_errors_safe(const std::string &context);


#endif
