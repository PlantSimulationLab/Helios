/** \file "RadiationModel.h" Primary header file for radiation transport model.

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

#ifndef RADIATION_MODEL
#define RADIATION_MODEL

#include "CameraCalibration.h"
#include "Context.h"
#include "FluspectB.h"
#include "RayTracingBackend.h"
#include "json.hpp"

#include <utility>

//! Properties defining a radiation camera
struct CameraProperties {

    bool operator!=(const CameraProperties &rhs) const {
        return !(rhs == *this);
    }

    //! Camera sensor resolution (number of pixels) in the horizontal (.x) and vertical (.y) directions
    helios::int2 camera_resolution;

    //! Distance from the viewing plane to the focal plane (working distance for ray generation)
    float focal_plane_distance;

    //! Camera lens optical focal length in meters (characteristic of the lens, used for f-number and aperture calculations). This is the physical focal length, not the 35mm equivalent.
    float lens_focal_length;

    //! Diameter of the camera lens (lens_diameter = 0 gives a 'pinhole' camera with everything in focus)
    float lens_diameter;

    //! Camera horizontal field of view in degrees
    float HFOV;

    //! Ratio of camera horizontal field of view to vertical field of view (HFOV/VFOV). DEPRECATED: This parameter is auto-calculated from camera_resolution to ensure square pixels. Setting it explicitly will be ignored with a warning.
    float FOV_aspect_ratio;

    //! Physical sensor width in mm (default 35mm full-frame)
    float sensor_width_mm;

    //! Camera manufacturer (e.g., "Canon", "Nikon", "Apple"). Maps to the EXIF Make tag (0x010F). Empty => "Helios" is written.
    std::string manufacturer;

    //! Camera model name (e.g., "Nikon D700", "Canon EOS 5D")
    std::string model;

    //! Lens make/manufacturer (e.g., "Canon", "Nikon")
    std::string lens_make;

    //! Lens model name (e.g., "AF-S NIKKOR 50mm f/1.8G")
    std::string lens_model;

    //! Lens specification (e.g., "50mm f/1.8", "18-55mm f/3.5-5.6")
    std::string lens_specification;

    //! Exposure mode: "auto" (automatic exposure), "ISOXXX" (ISO-based, e.g., "ISO100"), or "manual" (no automatic exposure scaling). ISO mode is calibrated to match auto-exposure at reference settings (ISO 100, 1/125s, f/2.8) for typical Helios
    //! scenes.
    std::string exposure;

    //! Camera shutter speed in seconds (used for ISO-based exposure calculations). Example: 1/125 second = 0.008
    float shutter_speed;

    //! Target centre-weighted mean scene luminance for "auto" exposure of an RGB camera, as a fraction of full scale
    /**
     * Auto exposure scales an RGB camera's image so that its centre-weighted mean luminance lands here, as a camera's meter does
     * (\ref RadCamExposure). The luminance is that of the final linear sRGB image, after white balance and colour correction, and
     * each pixel is weighted by exp(-(dx^2 + dy^2)), with dx and dy its offsets from the image centre in units of 0.35 of the image
     * width and height. The default of 0.235 reproduces the exposure that real cameras choose: it was fitted, together with the
     * tone curve (\ref CameraProperties::tone_curve), to the in-camera JPEGs of 413 camera models. A scene darker or brighter
     * than typical (e.g. a canopy imaged from above) may call for a lower or higher value.
     *
     * Ignored when exposure is "manual" or "ISOXXX", and by cameras that are not RGB cameras.
     */
    float exposure_target = 0.235f;

    //! White balance mode: "auto" (default) or "off" (no white balance correction)
    /**
     * With "auto", the camera's red, green and blue bands (identified as described in \ref RadCamRGBBands) are scaled so that a spectrally flat surface renders neutral under the light reaching the
     * surfaces in view, as seen through the camera's spectral responses. See \ref RadCamWhiteBalance.
     */
    std::string white_balance;

    //! Colour correction mode: "auto" (default) or "off" (keep the camera's own RGB)
    /**
     * With "auto", a camera whose red, green and blue bands all have spectral responses (\ref RadiationModel::setCameraSpectralResponse()) converts its images from its own RGB to linear sRGB with a
     * 3x3 colour correction matrix, after white balance and before exposure, as a real camera does. The matrix is derived from the camera's spectral responses (see \ref RadCamColorCorrection and
     * \ref RadiationModel::getCameraColorCorrectionMatrix()). Cameras without spectral responses, and cameras that are not RGB, are not changed. The raw camera data (global data
     * "camera_<label>_<band>", written by \ref RadiationModel::writeCameraImageDataEXR()) is never colour corrected.
     */
    std::string color_correction;

    //! Tone curve mode: "auto" (default) or "off" (sRGB encoding only)
    /**
     * With "auto", \ref RadiationModel::writeCameraImage() passes an RGB camera's image through the tone curve that real cameras apply
     * in their JPEGs before encoding it as sRGB: it darkens shadows and rolls off highlights, which gives images the contrast of a
     * camera's own JPEG. The curve was measured on the in-camera JPEGs of 413 camera models (\ref RadCamToneCurve) and goes with
     * the default auto exposure. Only the written images are affected; the camera's pixel data (\ref RadiationModel::getCameraPixelData())
     * and raw data stay linear. Cameras that are not RGB cameras are never tone mapped.
     */
    std::string tone_curve;

    /**! \brief Camera optical zoom multiplier (1.0 = no zoom, 2.0 = 2x zoom, etc.)
     *
     * This parameter scales the horizontal field of view (HFOV) during rendering: effective_HFOV = HFOV / camera_zoom.
     * The HFOV parameter represents the reference field of view at zoom=1.0. When zoom > 1.0, the effective FOV
     * becomes narrower (telephoto effect). When zoom < 1.0, the effective FOV becomes wider.
     *
     * IMPORTANT: All camera metadata exported to JSON (focal_length, sensor dimensions, etc.) reflect the REFERENCE
     * state at zoom=1.0, not the zoomed state. The zoom value itself is written to metadata as "zoom" so users
     * can reconstruct the effective parameters.
     *
     * Example: HFOV=60° with camera_zoom=2.0 renders with an effective HFOV of 30° (2x optical zoom).
     */
    float camera_zoom;

    CameraProperties() {
        camera_resolution = helios::make_int2(512, 512);
        focal_plane_distance = 1;
        lens_focal_length = 0.05; // 50mm default
        lens_diameter = 0.05;
        FOV_aspect_ratio = 0.f; // Sentinel value: 0 means auto-calculate from camera_resolution
        HFOV = 20.f;
        sensor_width_mm = 35.f;
        model = "generic";
        exposure = "auto";
        shutter_speed = 1.f / 125.f; // 1/125 second (standard default)
        white_balance = "auto";
        color_correction = "auto";
        tone_curve = "auto";
        camera_zoom = 1.0f;
    }

    bool operator==(const CameraProperties &rhs) const {
        return camera_resolution == rhs.camera_resolution && focal_plane_distance == rhs.focal_plane_distance && lens_focal_length == rhs.lens_focal_length && lens_diameter == rhs.lens_diameter && FOV_aspect_ratio == rhs.FOV_aspect_ratio &&
               HFOV == rhs.HFOV && sensor_width_mm == rhs.sensor_width_mm && manufacturer == rhs.manufacturer && model == rhs.model && lens_make == rhs.lens_make && lens_model == rhs.lens_model && lens_specification == rhs.lens_specification &&
               exposure == rhs.exposure && shutter_speed == rhs.shutter_speed && white_balance == rhs.white_balance && color_correction == rhs.color_correction && tone_curve == rhs.tone_curve && camera_zoom == rhs.camera_zoom;
    }
};

//! Properties defining a solar-induced chlorophyll fluorescence (SIF) camera.
/**
 * SIFCameraProperties inherits from CameraProperties (same image geometry, resolution,
 * spectral-response machinery) and adds controls for the Fluspect-B fluorescence model.
 * Per-band per-pixel output is retrieved via the usual `getCameraPixelData()` API.
 */
struct SIFCameraProperties : public CameraProperties {

    //! Excitation wavelength bin width in nm. Helios auto-creates internal radiation
    //! bands spanning 400-750 nm at this resolution to compute the per-leaf incident excitation
    //! flux across the excitation range. Smaller values give more accurate fluorescence at the cost of
    //! more band launches and more memory. Must be > 0.
    float excitation_bin_width_nm = 10.f;

    //! Scattering depth used for the auto-generated excitation bands that drive SIF.
    //! At the default of 0, only excitation arriving directly from the sources is counted —
    //! fast, but leaves inside a canopy miss the excitation scattered to them by other leaves
    //! (most in the far-red end of the range, where leaf rho+tau is large). Set to
    //! >=1 to include inter-leaf scattering in the excitation flux; each additional
    //! scattering iteration roughly doubles the excitation-dispatch cost but captures
    //! the contribution of reflected and transmitted light from neighboring leaves.
    uint excitation_scattering_depth = 0;

    SIFCameraProperties() : CameraProperties() {
    }
};

//! Properties defining lens flare rendering parameters
struct LensFlareProperties {

    //! Number of aperture blades (affects starburst pattern). 6 blades produces 6-pointed star, 8 blades produces 8-pointed star, etc.
    int aperture_blade_count = 6;

    //! Anti-reflective coating efficiency (0.0-1.0). Higher values reduce ghost intensity. Typical modern coatings are 0.96-0.99.
    float coating_efficiency = 0.96f;

    //! Scale factor for ghost reflection intensity (0.0-1.0+). Default 1.0 uses physically-derived intensity.
    float ghost_intensity = 1.0f;

    //! Scale factor for starburst/diffraction pattern intensity (0.0-1.0+). Default 1.0 uses physically-derived intensity.
    float starburst_intensity = 1.0f;

    //! Minimum normalized pixel intensity (0.0-1.0) required to generate lens flare. Pixels below this threshold are ignored.
    float intensity_threshold = 0.8f;

    //! Number of ghost reflections to render. More ghosts increase realism but also computation time.
    int ghost_count = 5;

    bool operator==(const LensFlareProperties &rhs) const {
        return aperture_blade_count == rhs.aperture_blade_count && coating_efficiency == rhs.coating_efficiency && ghost_intensity == rhs.ghost_intensity && starburst_intensity == rhs.starburst_intensity &&
               intensity_threshold == rhs.intensity_threshold && ghost_count == rhs.ghost_count;
    }

    bool operator!=(const LensFlareProperties &rhs) const {
        return !(rhs == *this);
    }
};

//! Data object for a radiation camera
struct RadiationCamera {

    // Constructor
    RadiationCamera(std::string initlabel, const std::vector<std::string> &band_label, const helios::vec3 &initposition, const helios::vec3 &initlookat, const CameraProperties &camera_properties, uint initantialiasing_samples) :
        label(std::move(initlabel)), band_labels(band_label), position(initposition), lookat(initlookat), antialiasing_samples(initantialiasing_samples) {
        for (const auto &band: band_label) {
            band_spectral_response[band] = "uniform";
        }
        focal_length = camera_properties.focal_plane_distance; // working distance for ray generation
        lens_focal_length = camera_properties.lens_focal_length; // optical focal length for aperture
        resolution = camera_properties.camera_resolution;
        lens_diameter = camera_properties.lens_diameter;
        HFOV_degrees = camera_properties.HFOV;
        FOV_aspect_ratio = camera_properties.FOV_aspect_ratio;
        sensor_width_mm = camera_properties.sensor_width_mm;
        manufacturer = camera_properties.manufacturer;
        model = camera_properties.model;
        lens_make = camera_properties.lens_make;
        lens_model = camera_properties.lens_model;
        lens_specification = camera_properties.lens_specification;
        exposure = camera_properties.exposure;
        exposure_target = camera_properties.exposure_target;
        shutter_speed = camera_properties.shutter_speed;
        white_balance = camera_properties.white_balance;
        color_correction = camera_properties.color_correction;
        tone_curve = camera_properties.tone_curve;
        camera_zoom = camera_properties.camera_zoom;
    }

    // Label for camera array
    std::string label;
    // Cartesian (x,y,z) position of camera array center
    helios::vec3 position;
    // Direction camera is pointed (normal vector of camera surface). This vector will automatically be normalized
    helios::vec3 lookat;
    // Physical dimensions of the camera lens
    float lens_diameter;
    // Resolution of camera sub-divisions (i.e., pixels)
    helios::int2 resolution;
    // camera focal length (working distance for ray generation)
    float focal_length;
    // lens optical focal length (for f-number and aperture calculations). This is the physical focal length, not the 35mm equivalent.
    float lens_focal_length;
    // camera horizontal field of view (degrees)
    float HFOV_degrees;
    // Ratio of camera horizontal field of view to vertical field of view
    float FOV_aspect_ratio;
    // Physical sensor width in mm
    float sensor_width_mm;
    //! Camera manufacturer (e.g., "Canon", "Nikon"). Maps to the EXIF Make tag; empty => "Helios" fallback.
    std::string manufacturer;
    // Camera model name
    std::string model;
    // Lens make/manufacturer
    std::string lens_make;
    // Lens model name
    std::string lens_model;
    // Lens specification
    std::string lens_specification;
    // Exposure mode: "auto", "ISOXXX" (e.g., "ISO100"), or "manual"
    std::string exposure;

    //! Target centre-weighted mean luminance for "auto" exposure (see CameraProperties::exposure_target)
    float exposure_target = 0.235f;
    // Camera shutter speed in seconds
    float shutter_speed;
    // White balance mode: "auto" or "off"
    std::string white_balance;
    //! Colour correction mode: "auto" or "off" (see CameraProperties::color_correction)
    std::string color_correction;
    //! Tone curve mode for written images: "auto" or "off" (see CameraProperties::tone_curve)
    std::string tone_curve;
    // Camera optical zoom multiplier
    float camera_zoom;
    // Camera type (rgb, spectral, or thermal)
    std::string camera_type;
    // Number of antialiasing samples per pixel
    uint antialiasing_samples;

    std::vector<std::string> band_labels;

    std::map<std::string, std::string> band_spectral_response;

    std::map<std::string, std::vector<float>> pixel_data;

    std::vector<uint> pixel_label_UUID;
    std::vector<float> pixel_depth;

    //! Label prefix of the sensor atmosphere spectra applied to this camera's images (empty if no atmosphere is applied). See RadiationModel::enableCameraAtmosphere().
    std::string atmosphere_label;

    //! Exposure gain that was actually applied to pixel data (1.0 if manual/no exposure)
    float applied_exposure_gain = 1.0f;

    //! White balance factors [R,G,B] that were actually applied to pixel data ({1,1,1} if off)
    helios::vec3 applied_white_balance_factors = helios::make_vec3(1.f, 1.f, 1.f);

    //! Bands rendered since the image was last processed (white balance, colour correction and exposure). RadiationModel::runBand() processes the image once every band of the camera has been rendered,
    //! so that an image is never processed twice and an image rendered one band at a time is processed once it is complete.
    std::set<std::string> bands_rendered_since_processing;

    //! Whether the image has been processed at least once. A processed image with some, but not all, bands rendered again since is incomplete, and cannot be read (RadiationModel::requireCompleteCameraImage()).
    bool image_processed = false;

    //! Colour correction matrix (row-major 3x3) applied to the current image by the automatic colour correction; empty if the current image is not colour corrected
    std::vector<float> applied_color_correction_matrix;

    //! White reference of each band rendered since the camera was last white balanced, summed over the camera's pixels
    /**
     * The value a band would take, summed over the image, if every surface in view were spectrally flat and perfectly white, lit by the light reaching it straight from the radiation sources and the
     * sky. Set by RadiationModel::runBand() when the band is rendered, and consumed by applyCameraWhiteBalance().
     */
    std::map<std::string, double> white_reference_band_totals;

    //! Flag indicating whether lens flare rendering is enabled for this camera
    bool lens_flare_enabled = false;

    //! Lens flare rendering properties
    LensFlareProperties lens_flare_properties;

    //! Normalize all pixel data in the camera such that the maximum pixel value is 1.0 and the minimum is 0.0 (no clamping applied)
    void normalizePixels();

    //! Apply auto-white balancing to image data based on Gray World assumption using Minkowski mean
    /**
     * \param[in] red_band_label Label for red channel band
     * \param[in] green_band_label Label for green channel band
     * \param[in] blue_band_label Label for blue channel band
     * \param[in] p [optional] Minkowski mean parameter. Default is 5.0.
     */
    void whiteBalance(const std::string &red_band_label, const std::string &green_band_label, const std::string &blue_band_label, float p = 5.0);

    //! Apply Gray Edge white balancing algorithm
    /**
     * Uses edge information to estimate illuminant, assuming edge differences are achromatic on average.
     * Works better than Gray World for vegetation and textured scenes.
     * \param[in] red_band_label Label for red channel band
     * \param[in] green_band_label Label for green channel band
     * \param[in] blue_band_label Label for blue channel band
     * \param[in] derivative_order [optional] Order of derivative (1 or 2). Default is 1.
     * \param[in] p [optional] Minkowski norm parameter. Default is 5.0.
     */
    void whiteBalanceGrayEdge(const std::string &red_band_label, const std::string &green_band_label, const std::string &blue_band_label, int derivative_order = 1, float p = 5.0);

    //! Apply White Patch white balancing algorithm
    /**
     * Assumes brightest pixels in the scene represent white objects under the illuminant.
     * \param[in] red_band_label Label for red channel band
     * \param[in] green_band_label Label for green channel band
     * \param[in] blue_band_label Label for blue channel band
     * \param[in] percentile [optional] Percentile of brightest pixels to use. Default is 0.99 (top 1%).
     */
    void whiteBalanceWhitePatch(const std::string &red_band_label, const std::string &green_band_label, const std::string &blue_band_label, float percentile = 0.99f);

    //! Apply Reinhard tone mapping curve to image data
    /**
     * The Reinhard curve applies a simple global tone mapping to compress high dynamic range into displayable range while preserving chroma.
     *
     * \param[in] red_band_label Label for red channel band
     * \param[in] green_band_label Label for green channel band
     * \param[in] blue_band_label Label for blue channel band
     */
    void reinhardToneMapping(const std::string &red_band_label, const std::string &green_band_label, const std::string &blue_band_label);

    //! Apply image gain
    /**
     * Computes the specified percentile of the per-pixel maximum channel values and multiplies all channels by the reciprocal of that percentile so that it is mapped to full white (1.0).
     *
     * \param[in] red_band_label Label for red channel band
     * \param[in] green_band_label Label for green channel band
     * \param[in] blue_band_label Label for blue channel band
     * \param[in] percentile [optional] Percentile to use for gain computation (e.g., 0.9 for 90th percentile).
     */
    void applyGain(const std::string &red_band_label, const std::string &green_band_label, const std::string &blue_band_label, float percentile = 0.95f);

    //! Applies HDR toning to the specified color bands based on the local adaptation method
    /**
     * \param[in] red_band_label Label for the red color band to be processed.
     * \param[in] green_band_label Label for the green color band to be processed.
     * \param[in] blue_band_label Label for the blue color band to be processed.
     */
    void adjustSBC(const std::string &red_band_label, const std::string &green_band_label, const std::string &blue_band_label, float saturation, float brightness, float contrast);

    // Apply the color correction matrix to image data
    //   red_band_label: Label for red channel band
    //   green_band_label: Label for green channel band
    //   blue_band_label: Label for blue channel band
    // void applyCCM(const std::string &red_band_label, const std::string &green_band_label, const std::string &blue_band_label);

    //! Apply gamma compression to image data
    /**
     * Applies the standard sRGB electro-optical transfer function to each channel of a linear-light image—clamping negatives to zero and limiting outputs to [0,1]—thereby encoding the data into display-ready sRGB space.  This final step ensures that
     * pixel values map correctly to human‐perceived brightness on typical monitors.
     * \param[in] red_band_label Label for red channel band
     * \param[in] green_band_label Label for green channel band
     * \param[in] blue_band_label Label for blue channel band
     */
    void gammaCompress(const std::string &red_band_label, const std::string &green_band_label, const std::string &blue_band_label);

    /**
     * \brief Performs global histogram equalization on the specified color bands.
     *
     * \param[in] red_band_label Label for the red band to be processed.
     * \param[in] green_band_label Label for the green band to be processed.
     * \param[in] blue_band_label Label for the blue band to be processed.
     */
    void globalHistogramEqualization(const std::string &red_band_label, const std::string &green_band_label, const std::string &blue_band_label);

    //! Apply percentile-based auto-exposure to optimize scene brightness
    /**
     * \param[in] red_band_label Label for red channel band
     * \param[in] green_band_label Label for green channel band
     * \param[in] blue_band_label Label for blue channel band
     * \param[in] gain_multiplier Additional gain factor to apply after auto-exposure
     */
    void autoExposure(const std::string &red_band_label, const std::string &green_band_label, const std::string &blue_band_label, float gain_multiplier);

    //! Apply camera exposure based on the camera's exposure setting
    /**
     * Applies exposure scaling to pixel_data based on the camera's exposure mode:
     * - "auto": For an RGB camera (one whose red, green and blue bands are given), a centre-weighted mean luminance target (CameraProperties::exposure_target); for any other camera except a
     *   thermal one, per-band normalization
     * - "ISOXXX" (e.g., "ISO100"): Fixed exposure based on ISO, shutter speed, and aperture settings.
     *   Calibrated to match auto-exposure at reference settings (ISO 100, 1/125s, f/2.8) for typical Helios scenes.
     *   Higher ISO/longer shutter/wider aperture → proportionally brighter.
     * - "manual": No automatic exposure scaling applied
     *
     * This method should be called after rendering is complete and pixel_data is populated.
     * \param[in] context Pointer to Helios context for accessing spectral data
     * \param[in] rgb_bands The camera's red, green and blue bands, from RadiationModel::cameraRGBBands(); empty if the camera is not an RGB camera
     * \param[in] effective_camera_type The camera's type from RadiationModel::effectiveCameraType(): "rgb", "spectral" or "thermal", or empty to infer it from the number of bands
     */
    void applyCameraExposure(helios::Context *context, const std::vector<std::string> &rgb_bands, const std::string &effective_camera_type);

    //! Apply automatic white balance correction to camera image data
    /**
     * Applies white balance correction based on the camera's white_balance setting:
     * - "auto": Scales the red, green and blue bands so that a spectrally flat surface renders neutral under the light illuminating the scene. The scale of each band is the reciprocal of
     *   its white reference total (white_reference_band_totals), normalized so that the band with the largest total keeps unit gain.
     * - "off": No white balance correction applied
     *
     * White balance is skipped for cameras that are not RGB cameras (rgb_bands empty), and until all three bands have been rendered since the last balance. For multi-channel images, white balance is applied
     * simultaneously to all channels.
     * \note With "auto", if the surfaces the camera sees receive no light in one of the bands (for example, the camera sees only sky), the image is left unbalanced and the reason is returned so
     * the caller can report it as a warning.
     *
     * This method should be called after rendering and exposure adjustment are complete.
     * \param[in] rgb_bands The camera's red, green and blue bands, from RadiationModel::cameraRGBBands(); empty if the camera is not an RGB camera
     * \return Empty if white balance was applied or was not needed; otherwise a message explaining why it was not applied.
     */
    std::string applyCameraWhiteBalance(const std::vector<std::string> &rgb_bands);

    //! Adjust brightness and contrast of image data
    /**
     * \param[in] red_band_label Label for red channel band
     * \param[in] green_band_label Label for green channel band
     * \param[in] blue_band_label Label for blue channel band
     * \param[in] brightness Brightness adjustment factor (1.0 = no change)
     * \param[in] contrast Contrast adjustment factor (1.0 = no change)
     */
    void adjustBrightnessContrast(const std::string &red_band_label, const std::string &green_band_label, const std::string &blue_band_label, float brightness, float contrast);

    //! Adjust color saturation of image data
    /**
     * \param[in] red_band_label Label for red channel band
     * \param[in] green_band_label Label for green channel band
     * \param[in] blue_band_label Label for blue channel band
     * \param[in] saturation Saturation adjustment factor (1.0 = no change, 0.0 = grayscale, >1.0 = more saturated)
     */
    void adjustSaturation(const std::string &red_band_label, const std::string &green_band_label, const std::string &blue_band_label, float saturation);

    //! The typical in-camera tone curve (CameraProperties::tone_curve)
    /**
     * Maps linear scene values, exposed with the default auto exposure, to display-linear values in [0, 1], to which sRGB encoding is then applied. Tabulated at
     * half-stop steps from the in-camera JPEGs of 413 camera models (raw.pixls.us samples, CC0), interpolated linearly in log2 of the input; below the table it is
     * linear through zero, and above it the output is 1.
     * \param[in] value Linear input value
     * \return Display-linear output value in [0, 1]
     */
    static float typicalCameraToneCurve(float value);

    //! Converts a linear color value to sRGB color space.
    /**
     * \param[in] x Input value to be converted. Values > 1.0 are clipped to white (1.0).
     * \return Corresponding value in the sRGB color space, clamped to [0.0, 1.0].
     */
    static float lin_to_srgb(float x) noexcept {
        // Clamp negative values to 0, bright values > 1.0 to white (1.0)
        if (x <= 0.0f)
            return 0.0f;
        if (x >= 1.0f)
            return 1.0f; // Bright pixels clipped to white
        return (x <= 0.0031308f) ? 12.92f * x : 1.055f * std::pow(x, 1.0f / 2.4f) - 0.055f;
    }

    //! Converts an sRGB color component to its linear representation.
    /**
     * \param[in] v sRGB color component in the range [0, 1]
     * \return Corresponding linear color component in the range [0, 1]
     */
    static float srgb_to_lin(float v) noexcept {
        return (v <= 0.04045f) ? v / 12.92f : std::pow((v + 0.055f) / 1.055f, 2.4f);
    }

private:
    //! Computes the luminance of a color given its red, green, and blue components.
    /**
     * \param[in] red Red component of the color.
     * \param[in] green Green component of the color.
     * \param[in] blue Blue component of the color.
     * \return The luminance value calculated as a weighted sum of the red, green, and blue components.
     */
    static float luminance(float red, float green, float blue) noexcept {
        return 0.2126f * red + 0.7152f * green + 0.0722f * blue;
    }
};

//! Struct to store camera tile information for tiled rendering
struct CameraTile {
    helios::int2 resolution; //!< Tile dimensions (width, height)
    helios::int2 offset; //!< Tile offset in full image (x, y)
};

//! Metadata for radiation camera image export
struct CameraMetadata {

    //! Full path to the associated image file
    std::string path;

    //! Camera intrinsic properties
    struct CameraProperties {
        int height; //!< Image height in pixels
        int width; //!< Image width in pixels
        int channels; //!< Number of spectral bands (1=grayscale, 3=RGB)
        std::string type; //!< Camera type: "rgb" (3-channel), "spectral" (1-N channel), or "thermal" (1 channel thermal)
        float focal_length; //!< Optical focal length in mm (physical focal length, not 35mm equivalent)
        std::string aperture; //!< Aperture f-stop (e.g., "f/2.8" or "pinhole")
        float sensor_width; //!< Physical sensor width in mm
        float sensor_height; //!< Physical sensor height in mm
        std::string model; //!< Camera model name (e.g., "Nikon D700", "generic")
        std::string lens_make; //!< Lens make/manufacturer (e.g., "Canon", "Nikon")
        std::string lens_model; //!< Lens model name (e.g., "AF-S NIKKOR 50mm f/1.8G")
        std::string lens_specification; //!< Lens specification (e.g., "50mm f/1.8", "18-55mm f/3.5-5.6")
        std::string exposure; //!< Exposure mode: "auto", "ISOXXX" (e.g., "ISO100"), or "manual"
        float shutter_speed; //!< Shutter speed in seconds (e.g., 0.008 for 1/125s)
        std::string white_balance; //!< White balance mode: "auto" or "off"
        float camera_zoom; //!< Camera optical zoom multiplier (1.0 = no zoom, 2.0 = 2x zoom)
    } camera_properties;

    //! Geographic location properties
    struct LocationProperties {
        float latitude; //!< Latitude in degrees (+N/-S)
        float longitude; //!< Longitude in degrees (+E/-W), the usual (ISO 6709) convention, opposite to the Context's (helios::Location counts longitude positive West)
    } location_properties;

    //! Image acquisition properties
    struct AcquisitionProperties {
        std::string date; //!< Acquisition date (YYYY-MM-DD format)
        std::string time; //!< Acquisition time (HH:MM:SS format)
        float UTC_offset; //!< Offset of local time from UTC in hours, positive East as in ISO 8601 and the EXIF OffsetTime tags (UTC-8 is -8), opposite to the Context's (helios::Location counts it positive West)
        float camera_height_m; //!< Camera height above ground in meters
        float camera_angle_deg; //!< Camera tilt angle from horizontal (0=horizontal, 90=down)
        std::string light_source; //!< Lighting type: "sunlight", "artificial", "mixed", or "none"
    } acquisition_properties;

    //! Image processing corrections applied to the image
    struct ImageProcessingProperties {
        float saturation_adjustment = 1.f; //!< Saturation adjustment factor (1.0 = no change)
        float brightness_adjustment = 1.f; //!< Brightness adjustment factor (1.0 = no change)
        float contrast_adjustment = 1.f; //!< Contrast adjustment factor (1.0 = no change)
        float exposure_gain = 1.f; //!< Exposure gain that was applied to pixel data (1.0 = no gain)
        helios::vec3 white_balance_factors = helios::make_vec3(1.f, 1.f, 1.f); //!< White balance per-channel multipliers [R,G,B] (1,1,1 = no correction)
        std::vector<float> color_correction_matrix; //!< Colour correction matrix (row-major 3x3) applied after white balance; empty if none was applied
        std::string tone_curve = "none"; //!< Tone curve applied to the written image: "typical camera" or "none"
        std::string color_space = "linear"; //!< Output color space: "linear" or "sRGB"
    } image_processing;

    //! Agronomic properties derived from plant architecture data
    struct AgronomicProperties {
        std::vector<std::string> plant_species; //!< List of unique plant species visible in image (from object data 'plant_name')
        std::vector<int> plant_count; //!< Number of plants per species, parallel to plant_species (from unique 'plantID' values)
        std::vector<float> plant_height_m; //!< Average height of plants per species in meters, parallel to plant_species (from object data 'plant_height')
        std::vector<float> plant_age_days; //!< Average age of plants per species in days, parallel to plant_species (from object data 'age')
        std::vector<std::string> plant_stage; //!< Most common phenological stage per species, parallel to plant_species (from object data 'phenology_stage')
        std::vector<float> leaf_area_m2; //!< Total visible leaf area per species in square meters, parallel to plant_species (computed from leaf primitive areas)
        std::string weed_pressure; //!< Weed pressure classification: "low" (0-20%), "moderate" (21-40%), "high" (>40%), or empty if no data
    } agronomic_properties;
};

//! Properties defining a radiation band
struct RadiationBand {

    //! Constructor
    explicit RadiationBand(std::string a_label, size_t directRayCount_default, size_t diffuseRayCount_default, float diffuseFlux_default, uint scatteringDepth_default, float minScatterEnergy_default) : label(std::move(a_label)) {
        directRayCount = directRayCount_default;
        diffuseRayCount = diffuseRayCount_default;
        diffuseFlux = diffuseFlux_default;
        scatteringDepth = scatteringDepth_default;
        minScatterEnergy = minScatterEnergy_default;
        diffuseExtinction = 0.f;
        diffuseDistNorm = 1.f;
        emissionFlag = true;
        wavebandBounds = helios::make_vec2(0, 0);
    }

    //! Label for band
    std::string label;

    //! Number of direct rays launched per element
    size_t directRayCount;

    //! Number of diffuse rays launched per element
    size_t diffuseRayCount;

    //! Diffuse component of radiation flux integrated over wave band
    float diffuseFlux;

    //! Distribution coefficient of ambient diffuse radiation for wave band
    float diffuseExtinction;

    //! Direction of peak in ambient diffuse radiation
    helios::vec3 diffusePeakDir;

    //! Diffuse distribution normalization factor
    float diffuseDistNorm;

    //! Prague sky model angular parameters for diffuse distribution
    //! (circumsolar_strength, circumsolar_width, horizon_brightness, normalization)
    //! If normalization (w component) == 0, Prague not active for this band
    helios::vec4 diffusePragueParams = helios::make_vec4(0, 0, 0, 0);

    //! Spectral distribution of diffuse radiation flux for wave band
    std::vector<helios::vec2> diffuse_spectrum;

    //! Scattering depth for wave band
    uint scatteringDepth;

    //! Minimum energy for scattering for wave band
    float minScatterEnergy;

    //! Flag that determines if emission calculations are performed for wave band
    bool emissionFlag;

    //! Whether emission is computed relative to a uniform reference blackbody field (see RadiationModel::enableEmissionReferenceField())
    bool emissionReferenceFieldFlag = false;

    //! Waveband range of band, (0,0) if the band was added without wavelength bounds
    helios::vec2 wavebandBounds;

    //! Whether the band was added with wavelength bounds
    /**
     * A band added without bounds stores (0,0). A band with bounds may start at 0 nm, so the bounds are set when either one is non-zero.
     * \return True if the band has wavelength bounds.
     */
    [[nodiscard]] bool hasWavebandBounds() const {
        return wavebandBounds.x != 0.f || wavebandBounds.y != 0.f;
    }
};

//! Possible types of radiation sources
enum RadiationSourceType { RADIATION_SOURCE_TYPE_COLLIMATED = 0, RADIATION_SOURCE_TYPE_SPHERE = 1, RADIATION_SOURCE_TYPE_SUN_SPHERE = 2, RADIATION_SOURCE_TYPE_RECTANGLE = 3, RADIATION_SOURCE_TYPE_DISK = 4 };

//! Radiation source data object
struct RadiationSource {
public:
    //! Constructor for collimated radiation source
    explicit RadiationSource(const helios::vec3 &position) : source_position(position) {
        source_type = RADIATION_SOURCE_TYPE_COLLIMATED;

        // initialize other unused variables
        source_position_scaling_factor = 1.f;
        source_flux_scaling_factor = 1.f;
    };

    //! Constructor for spherical radiation source
    RadiationSource(const helios::vec3 &position, float width) : source_position(position) {
        source_type = RADIATION_SOURCE_TYPE_SPHERE;

        source_width = helios::make_vec2(width, width);

        // initialize other unused variables
        source_position_scaling_factor = 1.f;
        source_flux_scaling_factor = 1.f;
    };

    //! Constructor for sun sphere radiation source
    RadiationSource(const helios::vec3 &position, float position_scaling_factor, float width, float flux_scaling_factor) :
        source_position(position), source_position_scaling_factor(position_scaling_factor), source_flux_scaling_factor(flux_scaling_factor) {
        source_type = RADIATION_SOURCE_TYPE_SUN_SPHERE;
        source_width = helios::make_vec2(width, width);
    };


    //! Constructor for rectangular radiation source
    RadiationSource(const helios::vec3 &position, const helios::vec2 &size, const helios::vec3 &rotation) : source_position(position), source_width(size), source_rotation(rotation) {
        source_type = RADIATION_SOURCE_TYPE_RECTANGLE;

        // initialize other unused variables
        source_position_scaling_factor = 1.f;
        source_flux_scaling_factor = 1.f;
    };

    //! Constructor for disk radiation source
    RadiationSource(const helios::vec3 &position, float width, const helios::vec3 &rotation) : source_position(position), source_rotation(rotation) {
        source_type = RADIATION_SOURCE_TYPE_DISK;

        source_width = helios::make_vec2(width, width);

        // initialize other unused variables
        source_position_scaling_factor = 1.f;
        source_flux_scaling_factor = 1.f;
    };

    //! Positions of radiation source
    helios::vec3 source_position;

    //! Source position factors used to scale position in case of a sun sphere source
    float source_position_scaling_factor;

    //! Spectral distribution of radiation source. Each element of the vector is a wavelength band, where .x is the wavelength in nm and .y is the spectral flux in W/m^2/nm.
    std::vector<helios::vec2> source_spectrum;

    std::string source_spectrum_label = "none";

    //! Cached version number of source spectrum for change detection
    uint64_t source_spectrum_version = 0;

    //! Widths for each radiation source (N/A for collimated sources)
    helios::vec2 source_width;

    //! Rotation (rx,ry,rz) for radiation source (area sources only)
    helios::vec3 source_rotation;

    //! Source flux factors used to scale flux in case of a sun sphere source
    float source_flux_scaling_factor;

    //! Types of all radiation sources
    RadiationSourceType source_type;

    //! Fluxes of radiation source for all bands
    std::map<std::string, float> source_fluxes;
};

namespace helios {
    //! Test-only accessor declared a friend of RadiationModel; defined in the plug-in's selfTest.cpp
    class RadiationModelTestHelper;
} // namespace helios

//! Radiation transport model plugin
class RadiationModel {
public:
    //! Default constructor
    explicit RadiationModel(helios::Context *context);

    //! Destructor
    ~RadiationModel();

    // Move operations (the unique_ptr backend member makes the model movable but not copyable)
    RadiationModel(RadiationModel &&) = default;
    RadiationModel &operator=(RadiationModel &&) = default;

    // Disable copy operations (unique_ptr member makes this non-copyable)
    RadiationModel(const RadiationModel &) = delete;
    RadiationModel &operator=(const RadiationModel &) = delete;

    //! Self-test
    /**
     * \return 0 if test was successful, 1 if test failed
     */
    static int selfTest(int argc = 0, char **argv = nullptr);

    /**
     * @brief Check if the GPU ray tracing backend is available
     *
     * Attempts to initialize the GPU backend (Vulkan or OptiX). If initialization
     * succeeds, the backend is functional. If it fails (e.g., no GPU or no driver),
     * returns false.
     *
     * Also returns false if the environment variable HELIOS_NO_GPU is set to a
     * non-zero value.
     *
     * The probe runs at most once per process and the result is cached, so this is
     * cheap to call repeatedly and never re-enters the GPU driver. A driver that
     * becomes usable after the first probe is not picked up until the process restarts.
     *
     * @return True if a GPU backend can be initialized successfully
     */
    static bool isGPUBackendAvailable();

    //! Disable/silence status messages
    /**
     * \note Error messages are still displayed.
     */
    void disableMessages();

    //! Enable status messages
    void enableMessages();

    //! Get the name of the active ray tracing backend (e.g., "OptiX 8.1", "Vulkan Compute")
    std::string getBackendName() const;

    //! Add optional output primitive data values to the Context
    /**
     * \param[in] label Name of primitive data (e.g., "reflectivity", "transmissivity")
     */
    void optionalOutputPrimitiveData(const char *label);

    //! Sets variable directRayCount, the number of rays to be used in direct radiation model.
    /**
     * \param[in] label Label used to reference the band
     * \param[in] N Number of rays
     * \note Default is 100 rays/primitive.
     * \note When multiple bands are run together in a single call to \ref RadiationModel::runBand(const std::vector<std::string> &labels) "runBand()", they share one ray launch, which uses the largest direct ray count among those bands. To use a different direct ray count for each band, run the bands in separate calls to \ref RadiationModel::runBand(const std::string &label) "runBand()".
     */
    void setDirectRayCount(const std::string &label, size_t N);

    //! Sets variable diffuseRayCount, the number of rays to be used in diffuse (ambient) radiation model.
    /**
     * \param[in] label Label used to reference the band
     * \param[in] N Number of rays
     * \note Default is 1000 rays/primitive.
     * \note When multiple bands are run together in a single call to \ref RadiationModel::runBand(const std::vector<std::string> &labels) "runBand()", they share one ray launch, which uses the largest diffuse ray count among those bands. This count is also used for the scattering iterations. To use a different diffuse ray count for each band, run the bands in separate calls to \ref RadiationModel::runBand(const std::string &label) "runBand()".
     */
    void setDiffuseRayCount(const std::string &label, size_t N);

    //! Diffuse (ambient) radiation flux
    /**
     * Diffuse component of radiation incident on a horizontal surface above all geometry in the domain.
     * \param[in] label Label used to reference the band
     * \param[in] flux Radiative flux
     * \note The diffuse sky fills the upper hemisphere only; rays leaving the domain below the horizon receive no diffuse radiation unless \ref RadiationModel::enableBelowHorizonDiffuseRadiation() "enableBelowHorizonDiffuseRadiation()" is called.
     * Radiation cameras still show sky below the horizon, the sky radiance at the horizon in the same azimuth, so that a finite domain does not render a black strip before the horizon.
     */
    void setDiffuseRadiationFlux(const std::string &label, float flux);

    //! Extinction coefficient of diffuse ambient radiation
    /**
     * The angular distribution of diffuse ambient radiation is computed according to N = Psi^-K, where Psi is the angle between the distribution peak (usually the sun direction) and the ambient direction, and K is the extinction coefficient. When
     * K=0 the ambient distribution is uniform, which is the default setting
     * \param[in] label Label used to reference the radiative band
     * \param[in] K Extinction coefficient value
     * \param[in] peak_dir Unit vector pointing in the direction of the peak in diffuse radiation (this is usually the sun direction)
     */
    void setDiffuseRadiationExtinctionCoeff(const std::string &label, float K, const helios::vec3 &peak_dir);

    //! Extinction coefficient of diffuse ambient radiation
    /**
     * The angular distribution of diffuse ambient radiation is computed according to N = Psi^-K, where Psi is the angle between the distribution peak (usually the sun direction) and the ambient direction, and K is the extinction coefficient. When
     * K=0 the ambient distribution is uniform, which is the default setting
     * \param[in] label Label used to reference the radiative band
     * \param[in] K Extinction coefficient value
     * \param[in] peak_dir Spherical direction of the peak in diffuse radiation (elevation and azimuth angles in radians, this is usually the sun direction)
     */
    void setDiffuseRadiationExtinctionCoeff(const std::string &label, float K, const helios::SphericalCoord &peak_dir);

    //! Apply the diffuse (ambient) sky radiation to rays that leave the domain below the horizon
    /**
     * By default, the diffuse sky only fills the upper hemisphere: a ray that leaves all geometry heading downward (e.g., past the edge of a finite ground, or from the underside of an isolated object) receives no ambient radiation. Calling this
     * function makes the sky fill the full sphere, so that such rays receive the same ambient radiation as rays leaving upward. This applies to all bands. Camera rays leaving below the horizon always see sky; by default
     * they see the sky radiance at the horizon in the same azimuth, and with this function called they see the sky's full-sphere angular pattern.
     * \note To avoid edge effects from a finite ground (where the domain edges are dark from below), use \ref RadiationModel::enforcePeriodicBoundary(const std::string &) "enforcePeriodicBoundary()" rather than this function.
     */
    void enableBelowHorizonDiffuseRadiation();

    //! Do not apply the diffuse (ambient) sky radiation to rays that leave the domain below the horizon (default)
    /**
     * See \ref RadiationModel::enableBelowHorizonDiffuseRadiation() "enableBelowHorizonDiffuseRadiation()".
     */
    void disableBelowHorizonDiffuseRadiation();

    //! Scale the global diffuse spectrum so its integral equals the specified value (=∫Sdλ)
    /**
     * Scales the global diffuse spectrum (set via setDiffuseSpectrum()) so that its integral over all wavelengths
     * equals the specified value. The scaled spectrum is applied to all existing radiation bands and will be
     * inherited by any bands created subsequently. This should be called after setDiffuseSpectrum().
     * \param[in] spectrum_integral Desired integration of spectral flux distribution across all wavelengths (=∫Sdλ)
     */
    void setDiffuseSpectrumIntegral(float spectrum_integral);

    //! Scale the global diffuse spectrum based on a prescribed integral between two wavelengths (=∫Sdλ)
    /**
     * Scales the global diffuse spectrum (set via setDiffuseSpectrum()) so that its integral between the specified
     * wavelengths equals the given value. The entire spectrum is scaled uniformly. The scaled spectrum is applied
     * to all existing radiation bands and will be inherited by any bands created subsequently.
     * \param[in] spectrum_integral Desired integration of spectral flux distribution between the specified wavelengths (=∫Sdλ)
     * \param[in] wavelength_min Lower bounding wavelength for integration range (nm)
     * \param[in] wavelength_max Upper bounding wavelength for integration range (nm)
     */
    void setDiffuseSpectrumIntegral(float spectrum_integral, float wavelength_min, float wavelength_max);

    //! Set the integral of the diffuse spectral flux distribution across all possible wavelengths (=∫Sdλ)
    /**
     * \param[in] band_label Label used to reference the band
     * \param[in] spectrum_integral Integration of source spectral flux distribution across all possible wavelengths (=∫Sdλ)
     * \note This function will call setDiffuseFlux() for all bands to update source fluxes based on the new spectrum integral
     */
    void setDiffuseSpectrumIntegral(const std::string &band_label, float spectrum_integral);

    //! Scale the source spectral flux distribution based on a prescribed integral between two wavelengths (=∫Sdλ)
    /**
     * \param[in] band_label Label used to reference the band
     * \param[in] spectrum_integral Integration of source spectral flux distribution between two wavelengths (=∫Sdλ)
     * \param[in] wavelength_min Lower bounding wavelength for wave band
     * \param[in] wavelength_max Upper bounding wavelength for wave band
     * \note This function will call setDiffuseFlux() for all bands to update source fluxes based on the new spectrum integral
     */
    void setDiffuseSpectrumIntegral(const std::string &band_label, float spectrum_integral, float wavelength_min, float wavelength_max);

    //! Add a spectral radiation band to the model
    /**
     * \param[in] label Label used to reference the band
     */
    void addRadiationBand(const std::string &label);

    //! Add a spectral radiation band to the model with explicit specification of the spectral wave band
    /**
     * \param[in] label Label used to reference the band
     * \param[in] wavelength_min Lower bounding wavelength for wave band in nm (must be >= 0; a band may start at 0 nm)
     * \param[in] wavelength_max Upper bounding wavelength for wave band in nm (must exceed wavelength_min by at least 1 nm)
     */
    void addRadiationBand(const std::string &label, float wavelength_min, float wavelength_max);

    //! Copy a spectral radiation band based on a previously created band
    /**
     * \param[in] old_label Label of old radiation band to be copied
     * \param[in] new_label Label of new radiation band to be created
     */
    void copyRadiationBand(const std::string &old_label, const std::string &new_label);

    //! Copy a spectral radiation band based on a previously created band and explicitly set new band wavelength range
    /**
     * \param[in] old_label Label of old radiation band to be copied
     * \param[in] new_label Label of new radiation band to be created
     * \param[in] wavelength_min Lower bounding wavelength for wave band in nm (must be >= 0)
     * \param[in] wavelength_max Upper bounding wavelength for wave band in nm (must exceed wavelength_min by at least 1 nm). Passing 0 for both bounds creates a band without wavelength bounds.
     */
    void copyRadiationBand(const std::string &old_label, const std::string &new_label, float wavelength_min, float wavelength_max);

    //! Check if a radiation band exists based on its label
    /**
     * \param[in] label Label used to reference the band
     */
    bool doesBandExist(const std::string &label) const;

    //! Disable emission calculations for all primitives in this band.
    /**
     * \param[in] label Label used to reference the band
     */
    void disableEmission(const std::string &label);

    //! Enable emission calculations for all primitives in this band.
    /**
     * \param[in] label Label used to reference the band
     */
    void enableEmission(const std::string &label);

    //! Compute emission in this band relative to a uniform reference blackbody field
    /**
     * If every surface and the sky radiated at one temperature, the radiation field would be uniform and each face would absorb
     * exactly (1 - rho - tau) times the blackbody emissive power, whatever the geometry. With this option, each face's
     * absorption from such a field, at the area-weighted mean blackbody emissive power of the scene, is added exactly, and rays
     * only sample the departure of each surface's emission and of the sky's radiance from it. Absorbed fluxes are unchanged on
     * average. An isothermal scene under a sky at the same temperature is then in exact radiative equilibrium at any ray count,
     * and the ray-sampling noise scales with the temperature differences in the scene. This helps most in enclosed or
     * near-isothermal scenes with surfaces of different emissivities (e.g., greenhouse interiors or growth chambers). In open
     * scenes under a sky much colder than the surfaces it can increase the noise somewhat, which is why it is off by default.
     * \param[in] label Label used to reference the band
     * \note The band must have emission enabled, a scattering depth of at least 1 and a diffuse ray count of at least 1, and must not
     * contain translucent covers or be a SIF emission band; \ref RadiationModel::runBand() raises an error otherwise.
     */
    void enableEmissionReferenceField(const std::string &label);

    //! Compute emission in this band without a reference blackbody field (the default)
    /**
     * \param[in] label Label used to reference the band
     * \sa enableEmissionReferenceField()
     */
    void disableEmissionReferenceField(const std::string &label);

    //! Add an external source of collimated radiation (i.e., source at infinite distance with parallel rays) assuming the default direction of (0,0,1)
    /**
     * \return Source identifier
     */
    uint addCollimatedRadiationSource();

    //! Add an external source of collimated radiation (i.e., source at infinite distance with parallel rays)
    /**
     * \param[in] direction Spherical coordinate pointing toward the radiation source (elevation and azimuth angles in radians)
     * \return Source identifier
     */
    uint addCollimatedRadiationSource(const helios::SphericalCoord &direction);

    //! Add an external source of collimated radiation (i.e., source at infinite distance with parallel rays)
    /**
     * \param[in] direction unit vector pointing toward the radiation source
     * \return Source identifier
     */
    uint addCollimatedRadiationSource(const helios::vec3 &direction);

    //! Add an external source of radiation that emits from the surface of a sphere.
    /**
     * \param[in] position (x,y,z) position of the center of the sphere radiation source
     * \param[in] radius Radius of the sphere radiation source
     * \return Source identifier
     */
    uint addSphereRadiationSource(const helios::vec3 &position, float radius);

    //! Add a sphere radiation source that models the sun assuming the default direction of (0,0,1)
    /**
     * \return Source identifier
     */
    uint addSunSphereRadiationSource();

    //! Add a sphere radiation source that models the sun
    /**
     * \param[in] sun_direction Spherical coordinate pointing towards the sun
     * \return Source identifier
     */
    uint addSunSphereRadiationSource(const helios::SphericalCoord &sun_direction);

    //! Add a sphere radiation source that models the sun
    /**
     * \param[in] sun_direction Unit vector pointing towards the sun
     * \return Source identifier
     */
    uint addSunSphereRadiationSource(const helios::vec3 &sun_direction);

    //! Add planar rectangular radiation source
    /**
     * \param[in] position  (x,y,z) position of the center of the rectangular radiation source
     * \param[in] size Length (.x) and width (.y) of rectangular source
     * \param[in] rotation_rad Rotation of the source in radians about the x- y- and z- axes (the sign of the rotation angle follows right-hand rule)
     * \return Source identifier
     */
    uint addRectangleRadiationSource(const helios::vec3 &position, const helios::vec2 &size, const helios::vec3 &rotation_rad);

    //! Add planar circular radiation source
    /**
     * \param[in] position  (x,y,z) position of the center of the disk radiation source
     * \param[in] radius Radius of disk source
     * \param[in] rotation_rad Rotation of the source in radians about the x- y- and z- axes (the sign of the rotation angle follows right-hand rule)
     * \return Source identifier
     */
    uint addDiskRadiationSource(const helios::vec3 &position, float radius, const helios::vec3 &rotation_rad);

    //! Delete an existing radiation source (any type)
    /**
     * \param[in] sourceID Identifier of radiation source
     */
    void deleteRadiationSource(uint sourceID);

    //! Set the integral of the source spectral flux distribution across all possible wavelengths (=∫Sdλ)
    /**
     * \param[in] source_ID ID of source
     * \param[in] source_integral Integration of source spectral flux distribution across all possible wavelengths (=∫Sdλ)
     * \note This function will call setSourceFlux() for all bands to update source fluxes based on the new spectrum integral
     */
    void setSourceSpectrumIntegral(uint source_ID, float source_integral);

    //! Scale the source spectral flux distribution based on a prescribed integral between two wavelengths (=∫Sdλ)
    /**
     * \param[in] source_ID ID of source
     * \param[in] source_integral Integration of source spectral flux distribution between two wavelengths (=∫Sdλ)
     * \param[in] wavelength_min Lower bounding wavelength for wave band
     * \param[in] wavelength_max Upper bounding wavelength for wave band
     * \note This function will call setSourceFlux() for all bands to update source fluxes based on the new spectrum integral
     */
    void setSourceSpectrumIntegral(uint source_ID, float source_integral, float wavelength_min, float wavelength_max);

    //! Set the flux of radiation source for this band.
    /**
     * \param[in] source_ID Identifier of radiation source
     * \param[in] band_label Label used to reference the band
     * \param[in] flux Radiative flux normal to the direction of radiation propagation
     */
    void setSourceFlux(uint source_ID, const std::string &band_label, float flux);

    //! Set the flux of multiple radiation sources for this band.
    /**
     * \param[in] source_ID Vector of radiation source identifiers
     * \param[in] band_label Label used to reference the band
     * \param[in] flux Radiative flux normal to the direction of radiation propagation
     */
    void setSourceFlux(const std::vector<uint> &source_ID, const std::string &band_label, float flux);

    //! Get the flux of radiation source for this band
    /**
     * \param[in] source_ID Identifier of radiation source
     * \param[in] band_label Label used to reference the band
     * \return Radiative flux normal to the direction of radiation propagation
     */
    float getSourceFlux(uint source_ID, const std::string &band_label) const;

    //! Set the position/direction of radiation source based on a Cartesian vector
    /**
     * \param[in] source_ID Identifier of radiation source
     * \param[in] position If the source is at a finite distance (sphere, rectangle or disk) - (x,y,z) position of the radiation source. If collimated or sun sphere source - (nx,ny,nz) vector pointing toward the source, whose length is ignored.
     */
    void setSourcePosition(uint source_ID, const helios::vec3 &position);

    //! Set the position/direction of radiation source based on a spherical vector
    /**
     * \param[in] source_ID Identifier of radiation source
     * \param[in] position If point source - (radius,elevation,azimuth) position of the radiation source (elevation and azimuth angles in radians). If collimated source - (elevation,azimuth) vector pointing toward the source (elevation and azimuth
     * angles in radians, radius is ignored).
     */
    void setSourcePosition(uint source_ID, const helios::SphericalCoord &position);

    //! Get the position/direction of radiation source
    /**
     * \param[in] source_ID Identifier of radiation source
     * \return If point source - (x,y,z) position of the radiation source. If collimated source - (nx,ny,nz) unit vector pointing toward the source.
     */
    helios::vec3 getSourcePosition(uint source_ID) const;

    //! Set the spectral distribution of a radiation source according to a vector of wavelength-intensity pairs.
    /**
     * \param[in] source_ID Identifier of radiation source.
     * \param[in] spectrum Vector containing spectral intensity data. Each index of "spectrum" gives the wavelength (.x) and spectral intensity (.y).
     */
    void setSourceSpectrum(uint source_ID, const std::vector<helios::vec2> &spectrum);

    //! Set the spectral distribution of multiple radiation sources according to a vector of wavelength-intensity pairs.
    /**
     * \param[in] source_ID Vector of radiation source identifiers.
     * \param[in] spectrum Vector containing spectral intensity data. Each index of "spectrum" gives the wavelength (.x) and spectral intensity (.y).
     */
    void setSourceSpectrum(const std::vector<uint> &source_ID, const std::vector<helios::vec2> &spectrum);

    //! Set the spectral distribution of a radiation source based on global data of wavelength-intensity pairs.
    /**
     * \param[in] source_ID Identifier of radiation source.
     * \param[in] spectrum_label Label of global data containing spectral intensity data (type of vec2). Each index of the global data gives the wavelength (.x) and spectral intensity (.y).
     */
    void setSourceSpectrum(uint source_ID, const std::string &spectrum_label);

    //! Set the spectral distribution of multiple radiation sources based on global data of wavelength-intensity pairs.
    /**
     * \param[in] source_ID Vector of radiation source identifiers.
     * \param[in] spectrum_label Label of global data containing spectral intensity data (type of vec2). Each index of the global data gives the wavelength (.x) and spectral intensity (.y).
     */
    void setSourceSpectrum(const std::vector<uint> &source_ID, const std::string &spectrum_label);

    //! Set the spectral distribution of diffuse ambient radiation for all bands based on global data of wavelength-intensity pairs.
    /**
     * \param[in] spectrum_label Label of global data containing spectral intensity data (type of vec2). Each index of the global data gives the wavelength (.x) and spectral intensity (.y).
     * \note For emission-enabled bands, getDiffuseFlux() returns 0 since diffuse sky radiation is not relevant for thermal bands. Use setDiffuseRadiationFlux() to manually set flux for emission bands if needed.
     */
    void setDiffuseSpectrum(const std::string &spectrum_label);

    //! Get the diffuse flux for a given band
    /**
     * \param[in] band_label Label used to reference the band
     * \return Diffuse flux for the band
     */
    float getDiffuseFlux(const std::string &band_label) const;

    //! Add a 3D model of the light source (rectangular, disk, and sphere) to the Context for visualization purposes
    void enableLightModelVisualization();

    //! Remove the 3D model of the light source from the Context
    void disableLightModelVisualization();

    //! Add a 3D model of the camera to the Context for visualization purposes
    void enableCameraModelVisualization();

    //! Remove the 3D model of the camera from the Context
    void disableCameraModelVisualization();

    //! Integrate a spectral distribution between two wavelength bounds
    /**
     * \param[in] object_spectrum Vector containing spectral data. Each index of "spectrum" gives the wavelength (.x) and spectral intensity/reflectivity (.y).
     * \param[in] wavelength_min Wavelength for lower bounds of integration
     * \param[in] wavelength_max Wavelength for upper bounds of integration
     * \return Integral of spectral data from wavelength_min to wavelength_max
     */
    float integrateSpectrum(const std::vector<helios::vec2> &object_spectrum, float wavelength_min, float wavelength_max) const;

    //! Integrate a spectral distribution across all wavelengths
    /**
     * \param[in] object_spectrum Vector containing spectral data. Each index of "spectrum" gives the wavelength (.x) and spectral intensity/reflectivity (.y).
     * \return Integral of spectral data from minimum to maximum wavelength
     */
    float integrateSpectrum(const std::vector<helios::vec2> &object_spectrum) const;

    //! Average spectral data between two wavelength bounds, weighted by a radiation source's spectral distribution
    /**
     * Computes \f$\int S_\lambda f_\lambda d\lambda / \int S_\lambda d\lambda\f$ from wavelength_min to wavelength_max, where \f$S\f$ is the source spectrum and \f$f\f$ the spectral data. Both
     * spectra are zero outside the wavelengths at which they are tabulated, so the source weights only the part of the interval its spectrum covers.
     * \param[in] source_ID Identifier of a radiation source. The source must have a spectrum (see setSourceSpectrum()).
     * \param[in] object_spectrum Vector containing spectral data. Each index of "spectrum" gives the wavelength (.x) and spectral intensity/reflectivity (.y).
     * \param[in] wavelength_min Wavelength for lower bounds of integration
     * \param[in] wavelength_max Wavelength for upper bounds of integration
     * \return Source-weighted average of the spectral data. An error is thrown if the source spectrum has no energy between the bounds.
     */
    float integrateSpectrum(uint source_ID, const std::vector<helios::vec2> &object_spectrum, float wavelength_min, float wavelength_max) const;

    //! Integrate the product of a radiation source spectral distribution, surface spectral data, and camera spectral response, normalized by the source spectrum
    /**
     * Computes \f$\int S_\lambda f_\lambda C_\lambda d\lambda / \int S_\lambda d\lambda\f$ over the wavelengths at which both the source spectrum \f$S\f$ and the camera response \f$C\f$
     * are tabulated. The surface spectral data \f$f\f$ is zero outside the wavelengths at which it is tabulated.
     * \param[in] source_ID Identifier of a radiation source. The source must have a spectrum (see setSourceSpectrum()).
     * \param[in] object_spectrum Vector containing surface spectral data. Each index of "spectrum" gives the wavelength (.x) and spectral intensity/reflectivity (.y).
     * \param[in] camera_spectrum Vector containing camera spectral response data. Each index of "spectrum" gives the wavelength (.x) and spectral intensity/reflectivity (.y).
     * \return Camera-weighted integral normalized by the source integral. An error is thrown if the source spectrum has no energy where the camera response is tabulated.
     */
    float integrateSpectrum(uint source_ID, const std::vector<helios::vec2> &object_spectrum, const std::vector<helios::vec2> &camera_spectrum) const;

    //! Average surface spectral data weighted by a camera spectral response
    /**
     * Computes \f$\int f_\lambda C_\lambda d\lambda / \int C_\lambda d\lambda\f$ over the wavelengths at which the camera response \f$C\f$ is tabulated. The surface spectral data \f$f\f$ is
     * zero outside the wavelengths at which it is tabulated.
     * \param[in] object_spectrum Vector containing surface spectral data. Each index of "spectrum" gives the wavelength (.x) and spectral intensity/reflectivity (.y).
     * \param[in] camera_spectrum Vector containing camera spectral response data. Each index of "spectrum" gives the wavelength (.x) and spectral intensity/reflectivity (.y).
     * \return Camera-response-weighted average of the surface spectral data. An error is thrown if the camera response is zero everywhere.
     */
    float integrateSpectrum(const std::vector<helios::vec2> &object_spectrum, const std::vector<helios::vec2> &camera_spectrum) const;

    //! Integrate a source spectral distribution between two wavelength bounds
    /**
     * \param[in] source_ID Identifier of a radiation source.
     * \param[in] wavelength_min Wavelength for lower bounds of integration
     * \param[in] wavelength_max Wavelength for upper bounds of integration
     * \return Integral of spectral data from wavelength_min to wavelength_max
     */
    float integrateSourceSpectrum(uint source_ID, float wavelength_min, float wavelength_max) const;

    //! Scale an entire spectrum by a constant factor. Creates new global data for scaled spectrum.
    /**
     * \param[in] existing_global_data_label Label of global data containing spectral data (type of vec2). Each index of the global data gives the wavelength (.x) and spectral intensity/reflectivity/transmissivity (.y).
     * \param[in] new_global_data_label Label of new global data to be created containing scaled spectral data (type of vec2).
     * \param[in] scale_factor Scaling factor.
     */
    void scaleSpectrum(const std::string &existing_global_data_label, const std::string &new_global_data_label, float scale_factor) const;

    //! Scale an entire spectrum by a constant factor. Performs scaling in-place.
    /**
     * \param[in] global_data_label Label of global data containing spectral data (type of vec2). Each index of the global data gives the wavelength (.x) and spectral intensity/reflectivity/transmissivity (.y).
     * \param[in] scale_factor Scaling factor.
     */
    void scaleSpectrum(const std::string &global_data_label, float scale_factor) const;

    //! Scale an entire spectrum by a random factor following a uniform distribution.
    /**
     * \param[in] existing_global_data_label Label of global data containing spectral data (type of vec2). Each index of the global data gives the wavelength (.x) and spectral intensity/reflectivity/transmissivity (.y).
     * \param[in] new_global_data_label Label of new global data to be created containing scaled spectral data (type of vec2).
     * \param[in] minimum_scale_factor Scaling factor minimum value in uniform distribution.
     * \param[in] maximum_scale_factor Scaling factor maximum value in uniform distribution.
     */
    void scaleSpectrumRandomly(const std::string &existing_global_data_label, const std::string &new_global_data_label, float minimum_scale_factor, float maximum_scale_factor) const;

    //! Blend one or more spectra together into a new spectrum
    /**
     * \param[in] new_spectrum_label Label for new spectrum global data, which is created by blending the input spectra.
     * \param[in] spectrum_labels Vector of global data labels for spectra to be blended.
     * \param[in] weights Vector of weights for each spectrum to be blended. The weights must sum to 1.0.
     * \note The input spectra can have different sizes, but must have matching wavelength values across all spectra. The output spectra will be the size of the overlapping portion of wavelengths.
     */
    void blendSpectra(const std::string &new_spectrum_label, const std::vector<std::string> &spectrum_labels, const std::vector<float> &weights) const;

    //! Blend one or more spectra together into a new spectrum, with random weights assigned to each input spectrum
    /**
     * \param[in] new_spectrum_label Label for new spectrum global data, which is created by blending the input spectra.
     * \param[in] spectrum_labels Vector of global data labels for spectra to be blended.
     * \note The input spectra can have different sizes, but must have matching wavelength values across all spectra. The output spectra will be the size of the overlapping portion of wavelengths.
     */
    void blendSpectraRandomly(const std::string &new_spectrum_label, const std::vector<std::string> &spectrum_labels) const;

    //! Configure automatic spectral interpolation based on primitive data values
    /**
     * This function sets up automatic interpolation between different spectra based on the value of a primitive data field. When RadiationModel::updateRadiativeProperties() is called, for each primitive specified,
     * it will query the value of the primitive data field specified by primitive_data_query_label, perform nearest-neighbor interpolation to find the closest spectrum from the spectra vector,
     * and set the primitive data field specified by primitive_data_radprop_label to the label of the selected spectrum.
     * \param[in] primitive_UUIDs Vector of primitive UUIDs to apply interpolation to
     * \param[in] spectra Vector of global data labels containing spectral data (type std::vector<helios::vec2>). Each label must reference valid global data.
     * \param[in] values Vector of primitive data values mapping to each spectrum. Must be the same length as spectra vector.
     * \param[in] primitive_data_query_label Name of existing primitive data field to query for interpolation (e.g., "age")
     * \param[in] primitive_data_radprop_label Name of primitive data field to set with interpolated spectrum label (e.g., "reflectivity_spectrum" or "transmissivity_spectrum")
     * \note This function must be called before RadiationModel::updateRadiativeProperties(). The interpolation uses nearest-neighbor selection based on the absolute distance between the queried value and the provided mapping values.
     */
    void interpolateSpectrumFromPrimitiveData(const std::vector<uint> &primitive_UUIDs, const std::vector<std::string> &spectra, const std::vector<float> &values, const std::string &primitive_data_query_label,
                                              const std::string &primitive_data_radprop_label);

    //! Configure automatic spectral interpolation based on object data values
    /**
     * This function sets up automatic interpolation between different spectra based on the value of an object data field. When RadiationModel::updateRadiativeProperties() is called, for each object specified,
     * it will query the value of the object data field specified by object_data_query_label, perform nearest-neighbor interpolation to find the closest spectrum from the spectra vector,
     * and set the primitive data field specified by primitive_data_radprop_label to the label of the selected spectrum for all primitives belonging to that object.
     * \param[in] object_IDs Vector of object IDs to apply interpolation to
     * \param[in] spectra Vector of global data labels containing spectral data (type std::vector<helios::vec2>). Each label must reference valid global data.
     * \param[in] values Vector of object data values mapping to each spectrum. Must be the same length as spectra vector.
     * \param[in] object_data_query_label Name of existing object data field to query for interpolation (e.g., "age")
     * \param[in] primitive_data_radprop_label Name of primitive data field to set with interpolated spectrum label (e.g., "reflectivity_spectrum" or "transmissivity_spectrum")
     * \note This function must be called before RadiationModel::updateRadiativeProperties(). The interpolation uses nearest-neighbor selection based on the absolute distance between the queried value and the provided mapping values.
     * \note Although this function reads object data, it sets primitive data because radiative properties are defined per-primitive. All primitives belonging to the object will have their primitive data set.
     */
    void interpolateSpectrumFromObjectData(const std::vector<uint> &object_IDs, const std::vector<std::string> &spectra, const std::vector<float> &values, const std::string &object_data_query_label, const std::string &primitive_data_radprop_label);

    //! Set the maximum number of scattering iterations for a certain band
    /**
     * \param[in] label Label used to reference the band
     * \param[in] depth Maximum number of scattering iterations (default is 3; depth=0 turns scattering off)
     * \note The energy that would still be scattered after the last iteration is not dropped: the later iterations are summed as a geometric series, each primitive receiving its absorption in the last iteration times q/(1-q), where q is the fraction
     * of the energy launched in the last iteration that the surfaces it reaches scatter again (or, where q alternates between iterations, as between leaves and the ground, its absorption in the last two iterations times q2/(1-q2); see \ref RadScatter).
     * Radiation camera images are extrapolated the same way. A depth of 3 to 5 is therefore usually enough for absorbed fluxes and images, even for strongly scattering bands.
     * \note With a depth of 0, surfaces are black in the band: they absorb all the radiation they intercept, and cameras see only what they emit.
     */
    void setScatteringDepth(const std::string &label, uint depth);

    //! Set the energy threshold used to terminate scattering iterations early. Scattering iterations for the band stop when the maximum to-be-scattered flux among all primitives is less than "energy"
    /**
     * \param[in] label Label used to reference the band
     * \param[in] energy Flux threshold, in the units of the band's flux. The default of 0 never stops early, so the band runs to its scattering depth.
     * \note The energy left in flight when the iterations stop is accounted for as described in \ref RadiationModel::setScatteringDepth().
     */
    void setMinScatterEnergy(const std::string &label, float energy);

    //! Reduce the number of diffuse rays per primitive in later scattering iterations in proportion to the energy left to scatter (on by default)
    /**
     * Each scattering iteration launches less energy than the one before, so later iterations contribute less to the noise in the absorbed flux. With this on, iteration s uses N * E_s / E_0 rays per primitive, where N is the diffuse ray count, E_s
     * the energy launched in iteration s and E_0 that of the first scattering iteration (the band whose energy has decayed least sets the count when several bands run together), with a minimum of 16. For a fixed total number of rays this split
     * minimizes the noise. A band's last iteration is weighted by 1/(1-q), since the summed tail (see setScatteringDepth()) scales what it absorbs. The noise of the scattered part of the absorbed flux rises somewhat, most for deeply shaded
     * primitives and camera images, whose light comes mostly from scattering.
     */
    void enableScatteringRayReduction();

    //! Launch the full diffuse ray count in every scattering iteration
    /**
     * \sa enableScatteringRayReduction()
     */
    void disableScatteringRayReduction();

    //! Use a periodic boundary condition in one or more lateral directions
    /**
     * The scene repeats without limit in the periodic direction(s): a ray leaving the domain through one side re-enters it through the opposite side.
     * \param[in] boundary Lateral direction to enforce periodic boundary - choices are "x" (periodic only in x-direction), "y" (periodic only in y-direction), "xy" (periodic in both x- and y-directions),
     * or "none" (or an empty string) for no periodic boundary.
     * \note This method should be called prior to calling RadiationModel::updateGeometry(), otherwise the boundary condition will not be enforced. Each call replaces the boundary set by an earlier
     * call, including its excluded primitives and repeat limit.
     */
    void enforcePeriodicBoundary(const std::string &boundary);

    //! Use a periodic boundary condition in one or more lateral directions, with some primitives that do not repeat
    /**
     * The excluded primitives exist only in the central copy of the domain, for example a single object standing in an infinite canopy. The period is the width of the bounding box of the
     * primitives that do repeat, and every excluded primitive must lie laterally within it.
     * \param[in] boundary Lateral direction to enforce periodic boundary - choices are "x", "y", or "xy" (see \ref RadiationModel::enforcePeriodicBoundary(const std::string &) "enforcePeriodicBoundary()").
     * \param[in] excluded_UUIDs UUIDs of the primitives that are not repeated. Primitives added to the Context later are not excluded; excluded primitives deleted later are dropped from the list.
     * \note This method should be called prior to calling RadiationModel::updateGeometry(). The radiation fluxes of the repeated primitives are those of their copies in the central domain, which
     * every other copy shares: in camera images, light scattered by an excluded object, and the sky it hides, are seen around every copy of the primitives near it. Direct (beam) radiation is
     * evaluated per pixel, so cast shadows fall only where the object puts them.
     */
    void enforcePeriodicBoundary(const std::string &boundary, const std::vector<uint> &excluded_UUIDs);

    //! Use a periodic boundary condition that repeats the scene a limited number of times, optionally with some primitives that do not repeat
    /**
     * The scene is repeated max_repeats.x times on each side of the central domain in x, and max_repeats.y times on each side in y, giving a finite field of (2 max_repeats.x + 1) by
     * (2 max_repeats.y + 1) copies. A ray that leaves the field continues as one that leaves the scene (it reaches the sky or the radiation source). A limit of 0 gives the same result as no periodic
     * boundary in that direction.
     * \param[in] boundary Lateral direction to enforce periodic boundary - choices are "x", "y", or "xy" (see \ref RadiationModel::enforcePeriodicBoundary(const std::string &) "enforcePeriodicBoundary()").
     * \param[in] excluded_UUIDs UUIDs of the primitives that are not repeated, or an empty list (see \ref RadiationModel::enforcePeriodicBoundary(const std::string &, const std::vector<uint> &)
     * "enforcePeriodicBoundary()").
     * \param[in] max_repeats Number of copies on each side of the central domain in x and y. The value for a direction that is not periodic must be 0.
     * \note This method should be called prior to calling RadiationModel::updateGeometry(). Example: enforcePeriodicBoundary("xy", {}, make_int2(5, 5)) for an 11 by 11 field of copies.
     */
    void enforcePeriodicBoundary(const std::string &boundary, const std::vector<uint> &excluded_UUIDs, const helios::int2 &max_repeats);

    //! Add a radiation camera sensor
    /**
     * \param[in] camera_label A label that will be used to refer to the camera (e.g., "thermal", "multispectral", "NIR", etc.).
     * \param[in] band_label Labels for radiation bands to include in camera.
     * \param[in] position Cartesian (x,y,z) location of the camera sensor.
     * \param[in] lookat Cartesian (x,y,z) position at which the camera is pointed. The vector (lookat-position) is perpendicular to the camera face.
     * \param[in] camera_properties 'CameraProperties' struct containing intrinsic camera parameters.
     * \param[in] antialiasing_samples Number of ray samples per pixel. More samples will decrease noise/aliasing in the image, but will take longer to run.
     */
    void addRadiationCamera(const std::string &camera_label, const std::vector<std::string> &band_label, const helios::vec3 &position, const helios::vec3 &lookat, const CameraProperties &camera_properties, uint antialiasing_samples);

    //! Add a radiation camera sensor
    /**
     * \param[in] camera_label A label that will be used to refer to the camera (e.g., "thermal", "multispectral", "NIR", etc.).
     * \param[in] band_label Labels for radiation bands to include in camera.
     * \param[in] position Cartesian (x,y,z) location of the camera sensor.
     * \param[in] viewing_direction Spherical direction in which the camera is pointed (elevation and azimuth angles in radians).
     * \param[in] camera_properties 'CameraProperties' struct containing intrinsic camera parameters.
     * \param[in] antialiasing_samples Number of ray samples per pixel. More samples will decrease noise/aliasing in the image, but will take longer to run.
     */
    void addRadiationCamera(const std::string &camera_label, const std::vector<std::string> &band_label, const helios::vec3 &position, const helios::SphericalCoord &viewing_direction, const CameraProperties &camera_properties,
                            uint antialiasing_samples);

    //! Add a solar-induced chlorophyll fluorescence (SIF) camera sensor.
    /**
     * Creates a camera whose per-band flux is sourced from the Fluspect-B leaf
     * fluorescence model (Vilfan et al. 2016) rather than from scattered scene
     * radiation. Geometry, spectral-response, and per-band per-pixel output work
     * exactly like a regular radiation camera — only the emission physics differs.
     *
     * Each band in `emission_band_labels` must already exist (added via addRadiationBand
     * prior to calling this method). Those bands are flagged internally as SIF-emitting
     * and will use Fluspect-B-derived emission instead of Stefan-Boltzmann.
     *
     * Helios auto-creates internal radiation bands covering the Fluspect-B excitation
     * range (400-750 nm) at the resolution specified by
     * `camera_properties.excitation_bin_width_nm`, reusing a single excitation band set
     * across cameras with matching bin widths.
     *
     * Each emission band is bound to exactly one excitation bin width — the one from the
     * first camera that flags it. Re-flagging the same band with a different bin width
     * from a subsequent camera raises a \ref helios::helios_runtime_error() "helios_runtime_error". If you need two
     * different excitation resolutions on the same scene, use disjoint emission bands
     * for each resolution.
     *
     * The excitation-band scattering depth is controlled by
     * `camera_properties.excitation_scattering_depth` (default 0). At depth 0, only
     * excitation arriving directly from the sources is counted — fast, but leaves inside a
     * canopy miss excitation scattered by other leaves, most where leaf rho+tau is large.
     * Set >=1 to include inter-leaf scattering in the excitation flux. When
     * multiple SIF cameras share an excitation bin width, the highest requested
     * scattering depth applies to the shared excitation bands.
     *
     * \note Memory footprint: per-leaf excitation-flux storage scales as
     * `O(N_leaves * N_excitation_bands)`, where `N_excitation_bands = ceil(350 / bin_width_nm)`.
     * For 1 M primitives at 10 nm bin width, this is ~140 MB of float storage plus the
     * corresponding per-band GPU ray-trace buffers. Choose a coarser bin width for very
     * large canopies.
     *
     * \param[in] camera_label A label used to refer to this camera.
     * \param[in] emission_band_labels Labels of radiation bands to include as image channels.
     *            Each must have been added via addRadiationBand() with appropriate
     *            wavelength bounds and scattering depth for the SIF measurement.
     * \param[in] position Cartesian (x,y,z) location of the camera sensor.
     * \param[in] lookat Cartesian (x,y,z) position at which the camera is pointed.
     * \param[in] camera_properties SIFCameraProperties struct with intrinsic camera
     *            parameters and excitation_bin_width_nm.
     * \param[in] antialiasing_samples Number of ray samples per pixel (minimum 1).
     */
    void addSIFCamera(const std::string &camera_label, const std::vector<std::string> &emission_band_labels, const helios::vec3 &position, const helios::vec3 &lookat, const SIFCameraProperties &camera_properties, uint antialiasing_samples);

    //! Add a solar-induced chlorophyll fluorescence (SIF) camera sensor using a spherical viewing direction.
    /**
     * Same as the `lookat`-based overload; see that method's documentation for details.
     * \param[in] camera_label A label used to refer to this camera.
     * \param[in] emission_band_labels Labels of radiation bands to include as image channels.
     * \param[in] position Cartesian (x,y,z) location of the camera sensor.
     * \param[in] viewing_direction Spherical direction in which the camera is pointed.
     * \param[in] camera_properties SIFCameraProperties struct.
     * \param[in] antialiasing_samples Number of ray samples per pixel.
     */
    void addSIFCamera(const std::string &camera_label, const std::vector<std::string> &emission_band_labels, const helios::vec3 &position, const helios::SphericalCoord &viewing_direction, const SIFCameraProperties &camera_properties,
                      uint antialiasing_samples);

    //! Check whether a camera was added via addSIFCamera (vs. addRadiationCamera).
    /**
     * \param[in] camera_label Label of the camera.
     * \return true if the camera exists and is a SIF camera.
     */
    [[nodiscard]] bool isSIFCamera(const std::string &camera_label) const;


    //! Set the spectral response of a camera band based on reference to global data. This function version uses all the global data array to calculate the spectral response.
    /**
     * \param[in] camera_label Label for the camera to be set.
     * \param[in] band_label Label for the radiation band.
     * \param[in] global_data Label for global data containing camera spectral response data. This should be of type vec2 and contain wavelength-quantum efficiency pairs.
     * \note If global data in the standard camera spectral library is referenced, the library will be automatically loaded.
     */
    void setCameraSpectralResponse(const std::string &camera_label, const std::string &band_label, const std::string &global_data);

    //! Convert a camera's images to the radiance reaching a sensor above the atmosphere (e.g., a satellite)
    /**
     * After each camera ray trace, the radiance of every pixel in a band is replaced by \f$L_{path} + T_{dir}^{\uparrow} L_{pixel} + L_{adj}\f$, where the path radiance \f$L_{path}\f$, adjacency radiance \f$L_{adj}\f$ and upward direct
     * transmittance \f$T_{dir}^{\uparrow}\f$ are computed by SolarPosition::calculateSensorAtmosphereSpectra() and integrated over the band with the camera's spectral response. The transmittance is averaged over the band
     * weighted by the global irradiance and the spectral response.
     * \param[in] camera_label Label of the camera.
     * \param[in] atmosphere_label Label prefix passed to SolarPosition::calculateSensorAtmosphereSpectra() (reflective bands) and SolarPosition::calculateSensorThermalAtmosphere() (emission bands). The results must exist in
     * Context global data before the next runBand() call, and must have been computed for the direction from the camera's look-at point toward its position (to within 1 degree).
     * \note The scene should be illuminated with the "_direct_irradiance" and "_diffuse_irradiance" spectra computed by SolarPosition::calculateSensorAtmosphereSpectra(), so that the illumination and the view path share
     * one atmosphere.
     * \note Emission (thermal) bands are converted using the thermal atmosphere computed by SolarPosition::calculateSensorThermalAtmosphere() under the same label. They must have wavelength bounds within the range of the
     * thermal atmosphere spectra (5502-15326 nm). Each pixel's radiance gives a brightness temperature (150-400 K), and the pixel becomes the radiance of a blackbody at that temperature transmitted through the atmosphere and
     * integrated over the band with the camera's spectral response, plus the upwelling radiance integrated with the same response. Without a spectral response this is \f$\bar{\tau} L_{pixel} + L^{\uparrow}\f$, with
     * \f$\bar{\tau}\f$ the transmittance averaged over the band weighted by the Planck spectrum at the brightness temperature.
     * \note The spectra describe the camera's central viewing direction, so the camera should have a narrow field of view. Every pixel must see the scene (no sky), and reflective bands must lie within the wavelength range
     * of the atmosphere spectra (300-2600 nm at the default 1 nm resolution).
     * \note Use manual exposure (CameraProperties::exposure = "manual") and no white balance (CameraProperties::white_balance = "off") to obtain radiance values; any other setting rescales the images after the atmosphere is
     * applied.
     */
    void enableCameraAtmosphere(const std::string &camera_label, const std::string &atmosphere_label);

    //! Stop applying a sensor atmosphere to a camera's images
    /**
     * \param[in] camera_label Label of the camera.
     */
    void disableCameraAtmosphere(const std::string &camera_label);

    //! Give primitives that carry a surface class map a spectral texture whose classes scale the surface's library spectra
    /**
     * A primitive whose texture has a class map, such as the bark and fruit of a PlantArchitecture library model (see InternodeParameters::image_class_map_file and
     * InflorescenceParameters::fruit_class_map_file), carries the class map's path as the primitive data "spectral_class_map". The XML file of the same name beside the class map defines a
     * surface class map: the labels of the reflectivity (and optionally transmissivity) spectra of the surface, from the spectral library or the Context's global data, and a reflectance_scale for
     * each class (see \ref RadSpectralTexture). For each class map this registers the scaled spectra of its classes as global data "[spectrum]_[class map]_class[k]" (each class's reflectivity and
     * transmissivity are kept from summing to more than 1), registers the palette "surface_[class map]", where [class map] is the class map's file name without its extension, and assigns the
     * spectral texture to the primitives (see \ref helios::Context::setPrimitiveSpectralTexture()). Primitives without the data are left alone.
     *
     * A leaf of a PlantArchitecture library plant carries a class map defined relative to a leaf (a <leaf_class_map>). A leaf that still has the default spectra of its species, and no optical properties
     * of its own, is given the spectra of its tissues from the spectral library "plant_leaf_class_spectral_library.xml". Other leaves are left alone, since LeafOptics::run() derives their classes from
     * the properties it is given; so a plant can be given whole.
     *
     * A class map marked scales="body" is for a surface with a specular surface layer: each class's reflectance_scale s scales only the body under the layer, so its reflectivity is
     * a(1) + s (rho - a(1)) and its transmissivity s tau, where a(1) is what the layer of the primitives (their "specular_roughness" and "specular_n") reflects at normal incidence. The primitives'
     * layers are read here, so they must be set first, and primitives with different layers get separate palettes, "surface_[class map]_n[refractive index]_r[roughness]".
     * \param[in] UUIDs Primitives to consider.
     * \note Call this before \ref updateGeometry(), as a spectral texture assigned after it is not seen until the geometry is updated again.
     */
    void applySpectralClassMaps(const std::vector<uint> &UUIDs);

    //! Give every primitive in the Context that carries a surface class map a spectral texture (see \ref applySpectralClassMaps(const std::vector<uint>&))
    void applySpectralClassMaps();

    //! Set the camera spectral response based on a camera available in the standard camera spectral library (radiation/spectral_data/camera_spectral_library.xml).
    /**
     * Consult the documentation for available cameras in the library, or examine the file radiation/spectral_data/camera_spectral_library.xml.
     * The naming convention is that the response data for the band starts with the camera model (e.g., "iPhone11") followed by an underscore, then the band label.
     * In order for the response to be applied to the camera, the bands must all exist. For example, for iPhone11, there must exist bands "red", "green", and "blue".
     *
     * \param[in] camera_label Label for the camera to be set.
     * \param[in] camera_library_name Name of the camera in the standard camera spectral library (e.g., "iPhone11", "NikonD700", etc.).
     */
    void setCameraSpectralResponseFromLibrary(const std::string &camera_label, const std::string &camera_library_name);

    //! Reconstruct camera images by interpolating the outgoing flux across each facet, instead of holding it constant
    /**
     * A camera builds each pixel from a single outgoing flux value per primitive, so every pixel landing on a facet reads the same value and a coarsely tessellated surface renders as flat panels separated
     * by visible steps. With smoothing enabled, the direct radiation of the sources is evaluated for every pixel sample at the point it sees: a shadow ray toward one point on each source, drawn as the
     * radiation solve draws it, decides whether the source reaches the point, and what reaches it carries the cosine of a shading normal interpolated from the vertices the facets share. The rest of the
     * outgoing radiation is averaged onto those vertices, weighted by facet area, and interpolated across each facet from its corners. A tessellated curve then reads as a curve, without the darkening that
     * averaging the direct radiation would cause, a cast shadow falls where the geometry puts it within a facet, and the light fades across the terminator. The penumbra of the sun's disk and of a finite
     * source is resolved by the camera's antialiasing samples. Each pixel sample on smoothed geometry traces one shadow ray per source, which adds to the time cameras take (see the Camera Flux Smoothing
     * section of the radiation plug-in documentation).
     *
     * This applies to \a Tube, \a Sphere, \a Cone, \a Polymesh, \a Tile and \a AdaptiveTile objects. A \a Box or \a Disk object, and any primitive that belongs to no object, is left alone: its faces are
     * genuinely flat, so the per-facet value is already correct everywhere on them. A \a Polymesh must carry the face table that \ref helios::Context::loadOBJ() and \ref helios::Context::loadPLY() retain;
     * one assembled from loose primitives by \ref helios::Context::addPolymeshObject() has no topology and is left alone. No stored vertex normals are required.
     *
     * Primitives with a specular surface layer (`specular_roughness`) are smoothed completely: the layer's own outgoing component is interpolated like the flux, and its highlight and viewing-angle
     * dependence are evaluated with the shading normal. Vertices are shared across the rings of a \a Sphere and the segments of a \a Tube or \a Cone as well as around them. The transmittance of a
     * translucent cover (`glass_*`) a camera looks through still uses the cover's facet normal.
     *
     * \note This changes what the camera reports. A pixel no longer carries the outgoing flux of the primitive behind it, but a blend of that primitive's value with those of its neighbours and the direct
     * radiation at the point it sees, so pixel values no longer correspond exactly to the `radiation_flux_*` primitive data; averaged over a flat facet, the direct radiation in the image equals the
     * facet's own up to sampling noise. Nothing else is affected: the radiation solve, the `radiation_flux_*` values themselves, and the pixel-label and depth images are
     * all unchanged. Smoothing is off by default for this reason, and should be enabled deliberately.
     *
     * \param[in] crease_angle_degrees Angle between adjacent facet normals above which a shared edge is treated as a hard crease, so that flux is not averaged across it. Applies to \a Polymesh objects only,
     * whose facets may meet at a genuine edge that the tessellation resolved; the curved object types are smooth by construction and are never creased. Must be between 0 and 180 degrees.
     * \sa disableCameraFluxSmoothing(), isCameraFluxSmoothingEnabled()
     */
    void enableCameraFluxSmoothing(float crease_angle_degrees = 30.f);

    //! Reconstruct camera images by holding the outgoing flux constant across each facet
    /**
     * This is the default. Each pixel reports the outgoing flux of the primitive behind it.
     * \sa enableCameraFluxSmoothing()
     */
    void disableCameraFluxSmoothing();

    //! Use the default spectra of an object for its primitives that have no optical properties of their own
    /**
     * This is the default. A primitive for which nothing sets a reflectivity or transmissivity in any band of the model without emission (no spectrum, band value, glass or spectral texture, on the primitive or on its
     * material) takes the spectra named by the object data "default_reflectivity_spectrum" and "default_transmissivity_spectrum" of its parent object, if it has them, as the plants of the
     * PlantArchitecture library do. They are not used in a band with emission, or in a band they do not cover.
     * \sa disableDefaultSurfaceSpectra()
     */
    void enableDefaultSurfaceSpectra();

    //! Ignore the default spectra of objects, so that a primitive with no optical properties of its own absorbs everything
    /**
     * \sa enableDefaultSurfaceSpectra()
     */
    void disableDefaultSurfaceSpectra();

    //! Query whether camera flux smoothing is enabled
    /**
     * \return True if camera images are reconstructed by interpolating flux across each facet, false if the flux is held constant across it.
     */
    [[nodiscard]] bool isCameraFluxSmoothingEnabled() const;

    //! Get the crease angle used when smoothing camera flux across a mesh
    /**
     * \return Crease angle in degrees, as given to \ref enableCameraFluxSmoothing().
     */
    [[nodiscard]] float getCameraFluxSmoothingCreaseAngle() const;

    //! Add a radiation camera sensor loading all properties from the camera library
    /**
     * This method loads camera intrinsic parameters (resolution, field of view, sensor size)
     * and spectral response data from the camera library XML file. The camera is created with
     * the specified position and viewing direction.
     *
     * Available cameras can be found in plugins/radiation/camera_library/camera_library.xml.
     * The library includes cameras such as: Canon_20D, Nikon_D700, Nikon_D50, iPhone11, iPhone12ProMAX.
     *
     * Each camera in the library defines spectral bands (typically "red", "green", and "blue" for RGB cameras).
     * If these bands do not already exist in the radiation model, they will be automatically created
     * with emission disabled and scattering depth set to 3.
     *
     * \param[in] camera_label A label that will be used to refer to the camera instance.
     * \param[in] library_camera_label Label of the camera in the library (e.g., "Canon_20D", "iPhone11").
     * \param[in] position Cartesian (x,y,z) location of the camera sensor.
     * \param[in] lookat Cartesian (x,y,z) position at which the camera is pointed.
     * \param[in] antialiasing_samples Number of ray samples per pixel (minimum 1).
     */
    void addRadiationCameraFromLibrary(const std::string &camera_label, const std::string &library_camera_label, const helios::vec3 &position, const helios::vec3 &lookat, uint antialiasing_samples);

    //! Add a radiation camera sensor loading all properties from the camera library with custom band names
    /**
     * This overload allows specifying custom band labels instead of using the default labels from the
     * camera library XML file. This is useful when you want to use different band names than those
     * defined in the library (e.g., using "R", "G", "B" instead of "red", "green", "blue").
     *
     * The custom band labels are mapped to the spectral responses in the order they appear in the
     * camera library XML file. For example, if the XML defines spectral responses in order
     * "red", "green", "blue" and you provide band_labels = {"R", "G", "B"}, then "R" will use
     * the "red" spectral response, "G" will use "green", and "B" will use "blue".
     *
     * \param[in] camera_label A label that will be used to refer to the camera instance.
     * \param[in] library_camera_label Label of the camera in the library (e.g., "Canon_20D", "iPhone11").
     * \param[in] position Cartesian (x,y,z) location of the camera sensor.
     * \param[in] lookat Cartesian (x,y,z) position at which the camera is pointed.
     * \param[in] antialiasing_samples Number of ray samples per pixel (minimum 1).
     * \param[in] band_labels Custom band labels to use. Must have the same number of elements as there
     *                        are spectral responses defined in the camera library entry. The order must
     *                        correspond to the order of spectral_response elements in the XML.
     */
    void addRadiationCameraFromLibrary(const std::string &camera_label, const std::string &library_camera_label, const helios::vec3 &position, const helios::vec3 &lookat, uint antialiasing_samples, const std::vector<std::string> &band_labels);

    //! Set the position of the radiation camera.
    /**
     * \param[in] camera_label Label for the camera to be set.
     * \param[in] position Cartesian coordinate of camera position.
     */
    void setCameraPosition(const std::string &camera_label, const helios::vec3 &position);

    //! Get the position of the radiation camera.
    /**
     * \param[in] camera_label Label for the camera to be set.
     * \return Cartesian coordinate of camera position.
     */
    helios::vec3 getCameraPosition(const std::string &camera_label) const;

    //! Set the position the radiation camera is pointed toward (used to calculate camera orientation)
    /**
     * \param[in] camera_label Label for the camera to be set.
     * \param[in] lookat Cartesian coordinate of location camera is pointed toward.
     */
    void setCameraLookat(const std::string &camera_label, const helios::vec3 &lookat);

    //! Get the position the radiation camera is pointed toward (used to calculate camera orientation)
    /**
     * \param[in] camera_label Label for the camera to be set.
     * \return Cartesian coordinate of location camera is pointed toward.
     */
    helios::vec3 getCameraLookat(const std::string &camera_label) const;

    //! Set the orientation of the radiation camera based on a Cartesian vector
    /**
     * \param[in] camera_label Label for the camera to be set.
     * \param[in] direction Cartesian vector defining the orientation of the camera.
     */
    void setCameraOrientation(const std::string &camera_label, const helios::vec3 &direction);

    //! Set the orientation of the radiation camera based on a spherical coordinate
    /**
     * \param[in] camera_label Label for the camera to be set.
     * \param[in] direction Spherical coordinate defining the orientation of the camera (elevation and azimuth angles in radians).
     */
    void setCameraOrientation(const std::string &camera_label, const helios::SphericalCoord &direction);

    //! Get the orientation of the radiation camera based on a spherical coordinate
    /**
     * \param[in] camera_label Label for the camera to be set.
     * \return Spherical coordinate defining the orientation of the camera (elevation and azimuth angles in radians).
     */
    helios::SphericalCoord getCameraOrientation(const std::string &camera_label) const;

    //! Get the intrinsic parameters of an existing radiation camera
    /**
     * This method returns the current intrinsic optical and geometric parameters of a camera
     * including resolution, horizontal field of view, lens diameter, focal plane distance,
     * sensor width, model name, and the auto-calculated FOV aspect ratio.
     *
     * \param[in] camera_label Label identifying the camera to query. Camera must exist.
     * \return CameraProperties struct containing the current intrinsic parameters.
     * \note This method does not return camera position, lookat direction, or spectral band configuration.
     * \note The returned FOV_aspect_ratio is the auto-calculated value ensuring square pixels.
     * \note Throws helios_runtime_error if camera_label does not exist.
     */
    CameraProperties getCameraParameters(const std::string &camera_label) const;

    //! Update intrinsic parameters of an existing radiation camera
    /**
     * This method updates the intrinsic optical and geometric parameters of an existing camera.
     * The camera position, lookat direction, and spectral bands are preserved. All fields in
     * CameraProperties can be updated including resolution, HFOV, lens diameter, focal plane
     * distance, sensor width, and model name.
     *
     * \param[in] camera_label Label identifying the camera to update. Camera must already exist.
     * \param[in] camera_properties CameraProperties struct containing the new intrinsic parameters.
     * \note This method preserves the camera's position, lookat direction, and spectral band configuration.
     * \note The FOV_aspect_ratio field in camera_properties is ignored and recalculated from resolution.
     * \note If the resolution changes, any existing image data for this camera is discarded, because the per-pixel buffers are sized to the resolution at which the camera was
     * rendered. The camera must be re-rendered with \ref runBand() before its image can be written again. Changing other parameters leaves existing image data intact.
     * \note Throws helios_runtime_error if camera_label does not exist.
     */
    void updateCameraParameters(const std::string &camera_label, const CameraProperties &camera_properties);

    //! Get the labels for all radiation cameras that have been added to the radiation model
    /**
     * \return Vector of strings corresponding to each camera label.
     */
    std::vector<std::string> getAllCameraLabels();

    //! Enable automatic JSON metadata file writing for a camera
    /**
     * \param[in] camera_label Label for the camera to enable metadata writing for.
     * \note After calling this method, writeCameraImage() will automatically create a JSON metadata file alongside the image.
     * \note Metadata is automatically populated from camera properties and simulation context. Use getCameraMetadata() and setCameraMetadata() to customize.
     */
    void enableCameraMetadata(const std::string &camera_label);

    //! Enable automatic JSON metadata file writing for multiple cameras
    /**
     * \param[in] camera_labels Vector of camera labels to enable metadata writing for.
     * \note After calling this method, writeCameraImage() will automatically create a JSON metadata file alongside the image for each camera.
     * \note Metadata is automatically populated from camera properties and simulation context. Use getCameraMetadata() and setCameraMetadata() to customize.
     */
    void enableCameraMetadata(const std::vector<std::string> &camera_labels);

    //! Get the current metadata for a camera
    /**
     * \param[in] camera_label Label for the camera to get metadata for.
     * \return CameraMetadata struct containing current metadata for the camera.
     * \note Metadata is automatically populated when cameras are added. This method allows retrieval for inspection or modification.
     */
    CameraMetadata getCameraMetadata(const std::string &camera_label) const;

    //! Set metadata for a camera to be automatically written with images
    /**
     * \param[in] camera_label Label for the camera to set metadata for.
     * \param[in] metadata CameraMetadata struct containing metadata to be written with camera images.
     * \note When writeCameraImage() is called for this camera, a JSON metadata file will be automatically created alongside the image.
     */
    void setCameraMetadata(const std::string &camera_label, const CameraMetadata &metadata);

    //! Enable lens flare rendering for a camera
    /**
     * Enables physically-based lens flare effects including ghost reflections and starburst diffraction patterns.
     * Lens flare is applied as a post-processing step after the main radiation calculations.
     * \param[in] camera_label Label for the camera to enable lens flare for.
     * \note Use setCameraLensFlareProperties() to customize lens flare appearance.
     */
    void enableCameraLensFlare(const std::string &camera_label);

    //! Disable lens flare rendering for a camera
    /**
     * \param[in] camera_label Label for the camera to disable lens flare for.
     */
    void disableCameraLensFlare(const std::string &camera_label);

    //! Check if lens flare rendering is enabled for a camera
    /**
     * \param[in] camera_label Label for the camera to check.
     * \return true if lens flare is enabled, false otherwise.
     */
    [[nodiscard]] bool isCameraLensFlareEnabled(const std::string &camera_label) const;

    //! Set lens flare rendering properties for a camera
    /**
     * \param[in] camera_label Label for the camera to configure.
     * \param[in] properties LensFlareProperties struct containing the desired settings.
     * \note Lens flare must be enabled separately using enableCameraLensFlare().
     */
    void setCameraLensFlareProperties(const std::string &camera_label, const LensFlareProperties &properties);

    //! Get the current lens flare properties for a camera
    /**
     * \param[in] camera_label Label for the camera to get properties for.
     * \return LensFlareProperties struct containing current settings.
     */
    [[nodiscard]] LensFlareProperties getCameraLensFlareProperties(const std::string &camera_label) const;

    //! Adds all geometric primitives from the Context to OptiX
    /**
     * Calling this function explicitly is optional: \ref RadiationModel::runBand() automatically
     * builds the geometry before tracing, and rebuilds it when primitives have been added to or
     * deleted from the Context since the last build. It may still be called directly to control
     * when the cost of the build is incurred.
     */
    void updateGeometry();

    //! Adds certain geometric primitives from the Context to OptiX as specified by a list of UUIDs
    /**
     * Restricts the radiation model to the specified subset of Context primitives. Unlike the
     * no-argument overload, a subset build is never automatically rebuilt by
     * \ref RadiationModel::runBand(), since that would discard the specified subset. Call this
     * function again after modifying Context geometry to update the subset.
     * \param[in] UUIDs Vector of universal unique identifiers of Context primitives to be updated
     */
    void updateGeometry(const std::vector<uint> &UUIDs);

    //! Run the simulation for a single radiative band
    /**
     * \param[in] label Label used to reference the band (e.g., "PAR")
     * \note Before running the band simulation, you must add at least one radiative band to the simulation (see \ref RadiationModel::addRadiationBand()). Context geometry (see \ref RadiationModel::updateGeometry()) and
     * radiative properties (see RadiationModel::updateRadiativeProperties()) are updated automatically as needed.
     */
    void runBand(const std::string &label);

    //! Run the simulation for a multiple radiative bands
    /**
     * \param[in] labels Label used to reference the band (e.g., "PAR")
     * \note Before running the band simulation, you must add at least one radiative band to the simulation (see \ref RadiationModel::addRadiationBand()). Context geometry (see \ref RadiationModel::updateGeometry()) and
     * radiative properties (see RadiationModel::updateRadiativeProperties()) are updated automatically as needed.
     * \note All bands in the call are traced by a shared ray launch, so the direct and diffuse ray counts used are the largest values set for any of the bands (see \ref RadiationModel::setDirectRayCount() and \ref RadiationModel::setDiffuseRayCount()). Bands with lower ray counts receive more rays than requested. To use a different ray count for each band, run the bands in separate calls.
     */
    void runBand(const std::vector<std::string> &labels);

    //! Get the total absorbed radiation flux summed over all bands for each primitive
    std::vector<float> getTotalAbsorbedFlux();

    //! Get the radiative energy lost to the sky (surroundings)
    /**
     * \deprecated Not implemented by any ray-tracing backend: it always returned 0. It now raises an error, and will be removed in v2.0.
     */
    [[deprecated("getSkyEnergy() is not implemented and raises an error; it will be removed in v2.0")]]
    float getSkyEnergy();

    //! Calculate G(theta) (i.e., projected area fraction) for a group of primitives given a certain viewing direction
    /**
     * The group is all primitives given to the radiation model by \ref updateGeometry(), which must have been called. Each primitive, including every one that makes up a compound object, counts in proportion to its area.
     * \param[in] context Pointer to Helios context
     * \param[in] view_direction Viewing direction for projected area
     * \return Projected area fraction G(theta)
     */
    float calculateGtheta(helios::Context *context, helios::vec3 view_direction);

    void setCameraCalibration(CameraCalibration *CameraCalibration);

    //! Update the camera response for a given camera based on color board
    /**
     * \param[in] orginalcameralabel Label of camera to be used for simulation
     * \param[in] sourcelabels_raw Vector of labels of source spectra to be used for simulation
     * \param[in] cameraresponselabels Vector of labels of camera spectral responses
     * \param[in] wavelengthrange Wavelength range of the camera
     * \param[in] truevalues True image values of the color board
     * \param[in] calibratedmark Mark of the calibrated camera
     */
    void updateCameraResponse(const std::string &orginalcameralabel, const std::vector<std::string> &sourcelabels_raw, const std::vector<std::string> &cameraresponselabels, helios::vec2 &wavelengthrange,
                              const std::vector<std::vector<float>> &truevalues, const std::string &calibratedmark);

    //! Get the scale factor of the camera response for a given camera
    /**
     * \param[in] orginalcameralabel Label of camera to be used for simulation
     * \param[in] cameraresponselabels Vector of labels of camera spectral responses
     * \param[in] bandlabels Vector of labels of radiation bands to be used for simulation
     * \param[in] sourcelabels Vector of labels of source spectra to be used for simulation
     * \param[in] wavelengthrange Wavelength range of the camera
     * \param[in] truevalues True image values of the color board
     * \return scale factor
     */
    float getCameraResponseScale(const std::string &orginalcameralabel, const std::vector<std::string> &cameraresponselabels, const std::vector<std::string> &bandlabels, const std::vector<std::string> &sourcelabels, helios::vec2 &wavelengthrange,
                                 const std::vector<std::vector<float>> &truevalues);

    //! Run radiation imaging simulation
    /**
     * \param[in] cameralabel Label of camera to be used for simulation
     * \param[in] sourcelabels Vector of labels of source spectra to be used for simulation
     * \param[in] bandlabels Vector of labels of radiation bands to be used for simulation
     * \param[in] cameraresponselabels Vector of labels of camera spectral responses
     * \param[in] wavelengthrange Wavelength range of spectra
     * \param[in] fluxscale Scale factor for source flux
     * \param[in] diffusefactor Diffuse factor for diffuse radiation
     * \param[in] scatteringdepth Number of scattering events to simulate
     */
    void runRadiationImaging(const std::string &cameralabel, const std::vector<std::string> &sourcelabels, const std::vector<std::string> &bandlabels, const std::vector<std::string> &cameraresponselabels, helios::vec2 wavelengthrange,
                             float fluxscale = 1, float diffusefactor = 0.0005, uint scatteringdepth = 4);

    //! Run radiation imaging simulation
    /**
     * \param[in] cameralabels Vector of camera labels to be used for simulation
     * \param[in] sourcelabels Vector of labels of source spectra to be used for simulation
     * \param[in] bandlabels Vector of labels of radiation bands to be used for simulation
     * \param[in] cameraresponselabels Vector of labels of camera spectral responses
     * \param[in] wavelengthrange Wavelength range of spectra
     * \param[in] fluxscale Scale factor for source flux
     * \param[in] diffusefactor Diffuse factor for diffuse radiation
     * \param[in] scatteringdepth Number of scattering events to simulate
     */
    void runRadiationImaging(const std::vector<std::string> &cameralabels, const std::vector<std::string> &sourcelabels, const std::vector<std::string> &bandlabels, const std::vector<std::string> &cameraresponselabels, helios::vec2 wavelengthrange,
                             float fluxscale = 1, float diffusefactor = 0.0005, uint scatteringdepth = 4);

    //! Apply lens flare, brightness, contrast, and saturation corrections to an RGB camera image
    /**
     * This only applies to RGB cameras, and modifies the camera's linear pixel data in place. In order, it applies:
     * 1. lens flare, if enabled for the camera;
     * 2. brightness and contrast, applied per channel as v' = 0.5 + (v * brightness - 0.5) * contrast;
     * 3. saturation, interpolating each pixel about its luminance L as v' = L + saturation * (v - L).
     *
     * It does not gamma-compress: sRGB gamma is applied to a copy of the data when the image is written by writeCameraImage().
     * The intended order is runBand(), then optionally applyCameraColorCorrectionMatrix(), then applyCameraImageCorrections(), then writeCameraImage().
     * The parameters are saved to camera metadata if metadata export is enabled.
     *
     * \param[in] cameralabel Label of camera to be used for processing
     * \param[in] red_band_label Label of the red band
     * \param[in] green_band_label Label of the green band
     * \param[in] blue_band_label Label of the blue band
     * \param[in] saturation_adjustment [optional] Adjustment factor for saturation (default is 1.0, which means no adjustment)
     * \param[in] brightness_adjustment [optional] Adjustment factor for brightness (default is 1.0, which means no adjustment)
     * \param[in] contrast_adjustment [optional] Adjustment factor for contrast (default is 1.0, which means no adjustment)
     */
    void applyCameraImageCorrections(const std::string &cameralabel, const std::string &red_band_label, const std::string &green_band_label, const std::string &blue_band_label, float saturation_adjustment = 1.f, float brightness_adjustment = 1.f,
                                     float contrast_adjustment = 1.f);

    //! \deprecated Use applyCameraImageCorrections() instead
    [[deprecated("Use applyCameraImageCorrections() instead")]]
    void applyImageProcessingPipeline(const std::string &cameralabel, const std::string &red_band_label, const std::string &green_band_label, const std::string &blue_band_label, float saturation_adjustment = 1.f, float brightness_adjustment = 1.f,
                                      float contrast_adjustment = 1.f, float gain_adjustment = 1.f);

    //! Apply pre-computed color correction matrix to camera data
    /**
     * \param[in] camera_label Label of the camera to apply color correction to
     * \param[in] red_band_label Label for red channel band data
     * \param[in] green_band_label Label for green channel band data
     * \param[in] blue_band_label Label for blue channel band data
     * \param[in] ccm_file_path Path to XML file containing color correction matrix
     * \note A camera with spectral responses already colour corrects its images by default (CameraProperties::color_correction). Applying a second matrix on top of that would correct the colours
     * twice, so this method raises an error for a camera whose current image was colour corrected automatically; set CameraProperties::color_correction to "off" for that camera to apply your own matrix.
     */
    void applyCameraColorCorrectionMatrix(const std::string &camera_label, const std::string &red_band_label, const std::string &green_band_label, const std::string &blue_band_label, const std::string &ccm_file_path);

    //! Get the colour correction matrix a camera applies to its images
    /**
     * The matrix converts the camera's white-balanced red, green and blue to linear sRGB (\ref RadCamColorCorrection). It is derived from the camera's spectral responses: under CIE illuminant D65,
     * it is the 3x3 matrix whose rows each sum to 1 (so that white stays white) that best maps what the camera records from the reflectance spectra shipped with the radiation plug-in (colour
     * boards, leaves, soils, bark and fruit) to their colorimetric colour for the CIE 1931 standard observer, in the least-squares sense.
     * \param[in] camera_label Label of the camera
     * \return Matrix as three rows of three; pixel (r, g, b) becomes matrix * (r, g, b)
     * \note Raises an error if the matrix is undefined: when the camera's red, green and blue bands do not all have spectral responses, or the responses do not distinguish colours (e.g. the same
     * response in every band, or a band that responds only outside the visible range). The automatic colour correction leaves such a camera's images uncorrected and prints a warning.
     */
    [[nodiscard]] std::vector<std::vector<float>> getCameraColorCorrectionMatrix(const std::string &camera_label) const;


    //! Write camera data for one or more bands to a JPEG image
    /**
     * \param[in] camera Label for camera to be queried
     * \param[in] bands Vector of labels for radiative bands to be written
     * \param[in] imagefile_base Name for base of output image JPEG files (will also include the camera label and a frame number in the file name)
     * \param[in] image_path [optional] Path to directory where images should be saved. By default, it will be placed in the current working directory.
     * \param[in] frame [optional] A frame count number to be appended to the output image file (e.g., camera_thermal_00001.jpeg). By default, the frame count will be omitted from the file name. This value must be less than or equal to 99,999.
     * \param[in] flux_to_pixel_conversion [optional] A factor to convert radiative flux to 8-bit pixel values (0-255). By default, this value is 1.0, which means that the pixel values will be equal to the radiative flux. If the radiative flux is
     * very large or very small, it may be necessary to scale the flux to a more appropriate range for the image.
     * \return Name of the output image file that was written, or an empty string if the image could not be written (e.g., the camera or band does not exist, or the camera has not been rendered by \ref runBand() for the requested bands).
     * \note Image data is only available after \ref runBand() has been called with the requested bands and with the camera already added. A camera that was added after the last \ref runBand() call, or whose bands were never dispatched, has no
     * image data to write.
     */
    std::string writeCameraImage(const std::string &camera, const std::vector<std::string> &bands, const std::string &imagefile_base, const std::string &image_path = "./", int frame = -1, float flux_to_pixel_conversion = 1.f);

    //! Write normalized camera data (maximum value is 1) for one or more bands to a JPEG image
    /**
     * \param[in] camera Label for camera to be queried
     * \param[in] bands Vector of labels for radiative bands to be written
     * \param[in] imagefile_base Name for base of output image JPEG files (will also include the camera label and a frame number in the file name)
     * \param[in] image_path Path to directory where images should be saved
     * \param[in] frame [optional] A frame count number to be appended to the output image file (e.g., camera_thermal_00001.jpeg). By default, the frame count will be omitted from the file name. This value must be less than or equal to 99,999.
     * \return Name of the output image file that was written, or an empty string if the image could not be written (e.g., the camera or band does not exist, or the camera has not been rendered by \ref runBand() for the requested bands).
     */
    std::string writeNormCameraImage(const std::string &camera, const std::vector<std::string> &bands, const std::string &imagefile_base, const std::string &image_path = "./", int frame = -1);

    //! Write camera data for one band to an ASCII text file
    /**
     * \param[in] camera Label for camera to be queried
     * \param[in] band Label for radiative band to be written
     * \param[in] imagefile_base Name for base of output image JPEG files (will also include the camera label and a frame number in the file name)
     * \param[in] image_path [optional] Path to directory where images should be saved. By default, it will be placed in the current working directory.
     * \param[in] frame [optional] A frame count number to be appended to the output image file (e.g., camera_thermal_00001.jpeg). By default, the frame count will be omitted from the file name. This value must be less than or equal to 99,999.
     */
    void writeCameraImageData(const std::string &camera, const std::string &band, const std::string &imagefile_base, const std::string &image_path = "./", int frame = -1);

    //! Write camera pixel data to an EXR file with lossless float compression
    /**
     * \param[in] camera Label for camera to be queried
     * \param[in] band Label for radiative band to be written
     * \param[in] imagefile_base Name for base of output image files (will also include the camera label and a frame number in the file name)
     * \param[in] image_path [optional] Path to directory where images should be saved. By default, it will be placed in the current working directory.
     * \param[in] frame [optional] A frame count number to be appended to the output image file (e.g., camera_thermal_00001.exr). By default, the frame count will be omitted from the file name. This value must be less than or equal to 99,999.
     */
    void writeCameraImageDataEXR(const std::string &camera, const std::string &band, const std::string &imagefile_base, const std::string &image_path = "./", int frame = -1);

    //! Write multi-band camera pixel data to a single EXR file with lossless float compression
    /**
     * \param[in] camera Label for camera to be queried
     * \param[in] bands Labels for radiative bands to be written as separate channels in the EXR file
     * \param[in] imagefile_base Name for base of output image files (will also include the camera label and a frame number in the file name)
     * \param[in] image_path [optional] Path to directory where images should be saved. By default, it will be placed in the current working directory.
     * \param[in] frame [optional] A frame count number to be appended to the output image file (e.g., camera_thermal_00001.exr). By default, the frame count will be omitted from the file name. This value must be less than or equal to 99,999.
     */
    void writeCameraImageDataEXR(const std::string &camera, const std::vector<std::string> &bands, const std::string &imagefile_base, const std::string &image_path = "./", int frame = -1);

    //! Write image pixel labels to text file based on primitive data. Primitive data must have type 'float', 'double', 'uint', or 'int'.
    /**
     * \param[in] cameralabel Label of target camera
     * \param[in] primitive_data_label Name of the primitive data label
     * \param[in] imagefile_base Name for base of output image JPEG files (will also include the camera label and a frame number in the file name)
     * \param[in] image_path [optional] Path to directory where images should be saved. By default, it will be placed in the current working directory.
     * \param[in] frame [optional] A frame count number to be appended to the output file (e.g., camera_thermal_00001.txt). By default, the frame count will be omitted from the file name. This value must be less than or equal to 99,999.
     * \param[in] padvalue Pad value for the empty pixels
     */
    void writePrimitiveDataLabelMap(const std::string &cameralabel, const std::string &primitive_data_label, const std::string &imagefile_base, const std::string &image_path = "./", int frame = -1, float padvalue = NAN);

    //! Write image pixel labels to text file based on object data. Object data must have type 'float', 'double', 'uint', or 'int'.
    /**
     * \param[in] cameralabel Label of target camera
     * \param[in] object_data_label Name of the object data label
     * \param[in] imagefile_base Name for base of output image JPEG files (will also include the camera label and a frame number in the file name)
     * \param[in] image_path [optional] Path to directory where images should be saved. By default, it will be placed in the current working directory.
     * \param[in] frame [optional] A frame count number to be appended to the output file (e.g., camera_thermal_00001.txt). By default, the frame count will be omitted from the file name. This value must be less than or equal to 99,999.
     * \param[in] padvalue Pad value for the empty pixels
     */
    void writeObjectDataLabelMap(const std::string &cameralabel, const std::string &object_data_label, const std::string &imagefile_base, const std::string &image_path = "./", int frame = -1, float padvalue = NAN);

    //! Write depth image data to text file
    /**
     * \param[in] cameralabel Label of target camera
     * \param[in] imagefile_base Name for base of output image JPEG files (will also include the camera label and a frame number in the file name)
     * \param[in] image_path [optional] Path to directory where images should be saved. By default, it will be placed in the current working directory.
     * \param[in] frame [optional] A frame count number to be appended to the output image file (e.g., camera_depth_00001.txt). By default, the frame count will be omitted from the file name. This value must be less than or equal to 99,999.
     */
    void writeDepthImageData(const std::string &cameralabel, const std::string &imagefile_base, const std::string &image_path = "./", int frame = -1);

    //! Write depth image data to an EXR file with lossless float compression
    /**
     * \param[in] cameralabel Label of target camera
     * \param[in] imagefile_base Name for base of output image files (will also include the camera label and a frame number in the file name)
     * \param[in] image_path [optional] Path to directory where images should be saved. By default, it will be placed in the current working directory.
     * \param[in] frame [optional] A frame count number to be appended to the output image file (e.g., camera_depth_00001.exr). By default, the frame count will be omitted from the file name. This value must be less than or equal to 99,999.
     */
    void writeDepthImageDataEXR(const std::string &cameralabel, const std::string &imagefile_base, const std::string &image_path = "./", int frame = -1);

    //! Write depth image file, with grayscale normalized to the minimum and maximum depth values
    /**
     * \param[in] cameralabel Label of target camera
     * \param[in] imagefile_base Name for base of output image JPEG files (will also include the camera label and a frame number in the file name)
     * \param[in] max_depth Maximum depth value for normalization (e.g., the depth of the sky)
     * \param[in] image_path [optional] Path to directory where images should be saved. By default, it will be placed in the current working directory.
     * \param[in] frame [optional] A frame count number to be appended to the output image file (e.g., camera_depth_00001.txt). By default, the frame count will be omitted from the file name. This value must be less than or equal to 99,999.
     */
    void writeNormDepthImage(const std::string &cameralabel, const std::string &imagefile_base, float max_depth, const std::string &image_path = "./", int frame = -1);



    //! Write bounding boxes based on primitive data labels (Ultralytic's YOLO format). Primitive data must have type of 'uint' or 'int'.
    /**
     * \param[in] cameralabel Label of target camera
     * \param[in] primitive_data_label Name of the primitive data label. Primitive data must have type of 'uint' or 'int'.
     * \param[in] object_class_ID Object class ID to write for the labels in this group.
     * \param[in] image_file Name for base of output files (will also include the camera label and a frame number in the file name)
     * \param[in] classes_txt_file [optional] Name of text file to write class names. By default, it is "classes.txt".
     * \param[in] image_path [optional] Path to directory where images should be saved. By default, it will be placed in the current working directory.
     * \note The lengths of primitive_data_label and object_class_ID vectors must be the same.
     */
    void writeImageBoundingBoxes(const std::string &cameralabel, const std::string &primitive_data_label, const uint &object_class_ID, const std::string &image_file, const std::string &classes_txt_file = "classes.txt",
                                 const std::string &image_path = "./");

    //! Write bounding boxes based on primitive data labels (Ultralytic's YOLO format). Primitive data must have type of 'uint' or 'int'.
    /**
     * \param[in] cameralabel Label of target camera
     * \param[in] primitive_data_label Name of the primitive data label. Primitive data must have type of 'uint' or 'int'.
     * \param[in] object_class_ID Object class ID to write for the labels in this group.
     * \param[in] image_file Name for base of output files (will also include the camera label and a frame number in the file name)
     * \param[in] classes_txt_file [optional] Name of text file to write class names. By default, it is "classes.txt".
     * \param[in] image_path [optional] Path to directory where images should be saved. By default, it will be placed in the current working directory.
     * \note The lengths of primitive_data_label and object_class_ID vectors must be the same.
     */
    void writeImageBoundingBoxes(const std::string &cameralabel, const std::vector<std::string> &primitive_data_label, const std::vector<uint> &object_class_ID, const std::string &image_file, const std::string &classes_txt_file = "classes.txt",
                                 const std::string &image_path = "./");

    //! Write bounding boxes based on object data labels (Ultralytic's YOLO format). Object data must have type of 'uint' or 'int'.
    /**
     * \param[in] cameralabel Label of target camera
     * \param[in] object_data_label Name of the object data label. Object data must have type of 'uint' or 'int'.
     * \param[in] object_class_ID Object class ID to write for the labels in this group.
     * \param[in] image_file Name for base of output files (will also include the camera label and a frame number in the file name)
     * \param[in] image_path [optional] Path to directory where images should be saved. By default, it will be placed in the current working directory.
     * \param[in] classes_txt_file [optional] Name of text file to write class names. By default, it is "classes.txt".
     * \note The lengths of object_data_label and object_class_ID vectors must be the same.
     */
    void writeImageBoundingBoxes_ObjectData(const std::string &cameralabel, const std::string &object_data_label, const uint &object_class_ID, const std::string &image_file, const std::string &classes_txt_file = "classes.txt",
                                            const std::string &image_path = "./");

    //! Write bounding boxes based on object data labels (Ultralytic's YOLO format). Object data must have type of 'uint' or 'int'.
    /**
     * \param[in] cameralabel Label of target camera
     * \param[in] object_data_label Name of the object data label. Object data must have type of 'uint' or 'int'.
     * \param[in] object_class_ID Object class ID to write for the labels in this group.
     * \param[in] image_file Name for base of output files (will also include the camera label and a frame number in the file name)
     * \param[in] image_path [optional] Path to directory where images should be saved. By default, it will be placed in the current working directory.
     * \param[in] classes_txt_file [optional] Name of text file to write class names. By default, it is "classes.txt".
     * \note The lengths of object_data_label and object_class_ID vectors must be the same.
     */
    void writeImageBoundingBoxes_ObjectData(const std::string &cameralabel, const std::vector<std::string> &object_data_label, const std::vector<uint> &object_class_ID, const std::string &image_file,
                                            const std::string &classes_txt_file = "classes.txt", const std::string &image_path = "./");

    //! Write segmentation masks for primitive data in COCO JSON format. Primitive data must have type of 'uint' or 'int'.
    /**
     * \param[in] cameralabel Label of target camera
     * \param[in] primitive_data_label Name of the primitive data label. Object data must have type of 'uint' or 'int'.
     * \param[in] object_class_ID Object class ID to write for the labels in this group.
     * \param[in] json_filename Name of the output JSON file. Can include a relative path. If no extension is provided, ".json" will be added.
     * \param[in] image_file Name of the image file corresponding to these labels
     * \param[in] data_attribute_labels [optional] Vector of primitive or object data labels to calculate mean values within each mask and write as attributes. If empty or data doesn't exist, no attributes are added. By default, it is an empty
     * vector.
     * \param[in] append_file [optional] If true, the data will be appended to the existing COCO JSON file. If false, a new file will be created. By default, it is false.
     * \note The lengths of primitive_data_label and object_class_ID vectors must be the same.
     */
    void writeImageSegmentationMasks(const std::string &cameralabel, const std::string &primitive_data_label, const uint &object_class_ID, const std::string &json_filename, const std::string &image_file,
                                     const std::vector<std::string> &data_attribute_labels = {}, bool append_file = false);

    //! Write segmentation masks for primitive data in COCO JSON format. Primitive data must have type of 'uint' or 'int'.
    /**
     * \param[in] cameralabel Label of target camera
     * \param[in] primitive_data_label Name of the primitive data label. Object data must have type of 'uint' or 'int'.
     * \param[in] object_class_ID Object class ID to write for the labels in this group.
     * \param[in] json_filename Name of the output JSON file. Can include a relative path. If no extension is provided, ".json" will be added.
     * \param[in] image_file Name of the image file corresponding to these labels
     * \param[in] data_attribute_labels [optional] Vector of primitive or object data labels to calculate mean values within each mask and write as attributes. If empty or data doesn't exist, no attributes are added. By default, it is an empty
     * vector.
     * \param[in] append_file [optional] If true, the data will be appended to the existing COCO JSON file. If false, a new file will be created. By default, it is false.
     * \note The lengths of primitive_data_label and object_class_ID vectors must be the same.
     */
    void writeImageSegmentationMasks(const std::string &cameralabel, const std::vector<std::string> &primitive_data_label, const std::vector<uint> &object_class_ID, const std::string &json_filename, const std::string &image_file,
                                     const std::vector<std::string> &data_attribute_labels = {}, bool append_file = false);

    //! Write segmentation masks for object data in COCO JSON format. Object data must have type of 'uint' or 'int'.
    /**
     * \param[in] cameralabel Label of target camera
     * \param[in] object_data_label Name of the object data label. Object data must have type of 'uint' or 'int'.
     * \param[in] object_class_ID Object class ID to write for the labels in this group.
     * \param[in] json_filename Name of the output JSON file. Can include a relative path. If no extension is provided, ".json" will be added.
     * \param[in] image_file Name of the image file corresponding to these labels
     * \param[in] data_attribute_labels [optional] Vector of primitive or object data labels to calculate mean values within each mask and write as attributes. If empty or data doesn't exist, no attributes are added. By default, it is an empty
     * vector.
     * \param[in] append_file [optional] If true, the data will be appended to the existing COCO JSON file. If false, a new file will be created. By default, it is false.
     * \note The lengths of object_data_label and object_class_ID vectors must be the same.
     */
    void writeImageSegmentationMasks_ObjectData(const std::string &cameralabel, const std::string &object_data_label, const uint &object_class_ID, const std::string &json_filename, const std::string &image_file,
                                                const std::vector<std::string> &data_attribute_labels = {}, bool append_file = false);

    //! Write segmentation masks for object data in COCO JSON format. Object data must have type of 'uint' or 'int'.
    /**
     * \param[in] cameralabel Label of target camera
     * \param[in] object_data_label Name of the object data label. Object data must have type of 'uint' or 'int'.
     * \param[in] object_class_ID Object class ID to write for the labels in this group.
     * \param[in] json_filename Name of the output JSON file. Can include a relative path. If no extension is provided, ".json" will be added.
     * \param[in] image_file Name of the image file corresponding to these labels
     * \param[in] data_attribute_labels [optional] Vector of primitive or object data labels to calculate mean values within each mask and write as attributes. If empty or data doesn't exist, no attributes are added. By default, it is an empty
     * vector.
     * \param[in] append_file [optional] If true, the data will be appended to the existing COCO JSON file. If false, a new file will be created. By default, it is false.
     * \note The lengths of object_data_label and object_class_ID vectors must be the same.
     */
    void writeImageSegmentationMasks_ObjectData(const std::string &cameralabel, const std::vector<std::string> &object_data_label, const std::vector<uint> &object_class_ID, const std::string &json_filename, const std::string &image_file,
                                                const std::vector<std::string> &data_attribute_labels = {}, bool append_file = false);

    //! Write segmentation masks in COCO JSON format for the classes of spectral textures seen by a camera
    /**
     * Each connected region of pixels that see one class of a spectral texture (Context::setPrimitiveSpectralTexture()) becomes one annotation, whose COCO category ID is the class value, so that for
     * example the lesions of a leaf's class map become masks however many leaves they span. The class seen in each pixel is recorded as the global data
     * "camera_[camera]_pixel_spectral_class" whenever runBand() renders the camera (as for "camera_[camera]_pixel_UUID") and some primitive has a spectral texture. Classes have the same meaning in every palette of a class map, so the masks do not
     * depend on which palette is in use.
     * \param[in] cameralabel Label of target camera
     * \param[in] class_names Category name of each class to annotate, keyed by class value (1 or more). Classes not listed are not annotated.
     * \param[in] json_filename Name of the output JSON file. Can include a relative path. If no extension is provided, ".json" will be added.
     * \param[in] image_file Name of the image file corresponding to these labels
     * \param[in] data_attribute_labels [optional] Primitive or object data labels whose mean within each mask is written as attributes, as for writeImageSegmentationMasks(). By default, none.
     * \param[in] append_file [optional] If true, the data will be appended to the existing COCO JSON file. If false, a new file will be created. By default, it is false.
     */
    void writeImageSegmentationMasksBySpectralClass(const std::string &cameralabel, const std::map<uint, std::string> &class_names, const std::string &json_filename, const std::string &image_file,
                                                    const std::vector<std::string> &data_attribute_labels = {}, bool append_file = false);

private:
    // Helper functions for camera metadata export
    std::string detectLightingType() const;
    float calculateCameraTiltAngle(const helios::vec3 &position, const helios::vec3 &lookat) const;
    void computeAgronomicProperties(const std::string &camera_label, CameraMetadata::AgronomicProperties &props) const;
    void populateCameraMetadata(const std::string &camera_label, CameraMetadata &metadata) const;
    std::string writeCameraMetadataFile(const std::string &camera_label, const std::string &output_path = "./") const;

    //! Populate a `helios::ImageEXIFData` for the named camera using its properties and the Context's location/date/time.
    /**
     * Convention: +Y = geographic North, +X = East, +Z = up. The Helios `Location` longitude
     * convention (+W) is automatically flipped to the standard +E EXIF convention. Camera roll
     * is always 0 in this version (RadiationCamera has no up-vector).
     *
     * \param[in] camera_label Label of the target radiation camera.
     * \param[out] exif Metadata struct populated in place.
     */
    void populateImageEXIF(const std::string &camera_label, helios::ImageEXIFData &exif) const;

public:
    //! Set padding value for pixels do not have valid values
    /**
     * \param[in] cameralabel Label of target camera
     * \param[in] bandlabels Vector of labels of radiation bands to be used for simulation
     * \param[in] padvalues Vector of padding values for each band
     */
    void setPadValue(const std::string &cameralabel, const std::vector<std::string> &bandlabels, const std::vector<float> &padvalues);

    //! Calibrate camera
    /**
     * \param[in] orginalcameralabel Label of camera to be used for simulation
     * \param[in] sourcelabels Labels of source fluxes
     * \param[in] cameraresponselabels Labels of camera spectral responses
     * \param[in] bandlabels Labels of radiation bands
     * \param[in] scalefactor Scale factor for calibrated camera spectral response
     * \param[in] truevalues True image values of the color board
     * \param[in] calibratedmark Mark of the calibrated camera spectral response
     */
    void calibrateCamera(const std::string &orginalcameralabel, const std::vector<std::string> &sourcelabels, const std::vector<std::string> &cameraresponselabels, const std::vector<std::string> &bandlabels, const float scalefactor,
                         const std::vector<std::vector<float>> &truevalues, const std::string &calibratedmark);

    //! Calibrate camera
    /**
     * \param[in] originalcameralabel Label of camera to be used for simulation
     * \param[in] scalefactor Scale factor for calibrated camera spectral response
     * \param[in] truevalues True image values of the color board
     * \param[in] calibratedmark Mark of the calibrated camera spectral response
     */
    void calibrateCamera(const std::string &originalcameralabel, const float scalefactor, const std::vector<std::vector<float>> &truevalues, const std::string &calibratedmark);

    //! Color correction algorithm types for auto-calibration
    enum class ColorCorrectionAlgorithm {
        DIAGONAL_ONLY, //!< Simple diagonal scaling (white balance only)
        MATRIX_3X3_AUTO, //!< 3x3 matrix with automatic fallback to diagonal if unstable
        MATRIX_3X3_FORCE //!< Force 3x3 matrix calculation even if potentially unstable
    };

    //! Auto-calibrate camera image using colorboard reference values
    /**
     * Fits a colour correction matrix from the colour board patches (added with CameraCalibration) in the camera's view: the matrix that best maps, in the weighted least-squares
     * sense, the camera's mean linear RGB over each patch to the patch's reference colour, the colorimetric linear sRGB (CIE illuminant D65, CIE 1931 2-degree observer) of the
     * reflectance spectrum the patch was rendered with. Neutral patches count double. Patches seen by 10 pixels or fewer are left out. The corrected image is written sRGB encoded
     * (without the tone curve of \ref writeCameraImage()), and the exported matrix maps linear camera RGB to linear sRGB, as \ref applyCameraColorCorrectionMatrix() expects.
     * With MATRIX_3X3_AUTO, a diagonal correction is fitted instead, with a warning, if the patches in view do not determine a stable 3x3 matrix. Raises an error if no patch is in view,
     * or with MATRIX_3X3_FORCE if fewer than 6 patches of distinct colours are.
     * \param[in] camera_label Label of the camera that generated the image
     * \param[in] red_band_label Label for red channel band data
     * \param[in] green_band_label Label for green channel band data
     * \param[in] blue_band_label Label for blue channel band data
     * \param[in] output_file_path Path where corrected image will be written
     * \param[in] print_quality_report If true, prints calibration quality metrics to console
     * \param[in] algorithm Color correction algorithm to use (defaults to 3x3 matrix with auto-fallback)
     * \param[in] ccm_export_file_path Optional path to export the computed color correction matrix to XML file
     * \return Path to the written corrected image file
     * \note The matrix is fitted to the camera's own (white-balanced) RGB, as \ref applyCameraColorCorrectionMatrix() expects. If the camera's image was colour corrected automatically
     * (CameraProperties::color_correction "auto"), that correction is undone on a copy of the data before fitting, so the result is the same as for the same camera with color_correction "off".
     */
    std::string autoCalibrateCameraImage(const std::string &camera_label, const std::string &red_band_label, const std::string &green_band_label, const std::string &blue_band_label, const std::string &output_file_path,
                                         bool print_quality_report = false, ColorCorrectionAlgorithm algorithm = ColorCorrectionAlgorithm::MATRIX_3X3_AUTO, const std::string &ccm_export_file_path = "");

    //! Get camera pixel data for a specific band
    std::vector<float> getCameraPixelData(const std::string &camera_label, const std::string &band_label);

    //! Get the brightness temperature of each pixel of a camera in an emission band
    /**
     * The brightness temperature of a pixel is the temperature of a blackbody whose radiance in the band equals the pixel's radiance. Without a sensor atmosphere, the pixels of an emission band hold the
     * radiance in the band, \f$\sigma T^4 F_{\lambda_1-\lambda_2}(T)/\pi\f$ for a band with wavelength bounds (see \ref RadEmission) or \f$\sigma T^4/\pi\f$ for a band without bounds, whatever the
     * camera's spectral response, and this is inverted for T. With a sensor atmosphere (\ref enableCameraAtmosphere()), the pixels hold the radiance above the atmosphere weighted by the camera's spectral
     * response, and the result is the brightness temperature above the atmosphere: the T for which \f$\int C_\lambda B_\lambda(T) d\lambda\f$ over the band equals the pixel, as satellite thermal
     * products report it.
     * \param[in] camera_label Label of the camera.
     * \param[in] band_label Label of an emission band of the camera.
     * \return Brightness temperature of each pixel (K), in the order of \ref getCameraPixelData(). A pixel of zero radiance has a brightness temperature of 0 K.
     * \note The brightness temperature of a surface is its temperature only if its emissivity is 1. It also includes the radiation the surface reflects (e.g., from the sky), so it is not its temperature
     * divided by the emissivity to the 1/4 power. A surface temperature can be recovered from the pixel radiance L as the T for which \f$\varepsilon L_b(T) + (1-\varepsilon) L_{sky} = L\f$, where
     * \f$L_b\f$ is the blackbody radiance in the band.
     * \note The pixels must be radiances: the camera's exposure must be "manual", or "auto" for a thermal camera (a library camera of type "thermal", or a camera whose bands all have emission enabled
     * and wavelength bounds starting at 3000 nm or above), which automatic exposure leaves unscaled. Any other camera with "auto" exposure (including one imaging a band without bounds such as "LW"), or
     * one with "ISOXXX" exposure, scales its images and is refused.
     */
    [[nodiscard]] std::vector<float> getCameraPixelBrightnessTemperature(const std::string &camera_label, const std::string &band_label);

    //! Set camera pixel data for a specific band
    void setCameraPixelData(const std::string &camera_label, const std::string &band_label, const std::vector<float> &pixel_data);

private:
    //! Test-only accessor for the private members below
    /**
     * Defined solely in the plug-in's selfTest.cpp, so none of the test-support entry points
     * below are exposed to users of the library.
     */
    friend class helios::RadiationModelTestHelper;

    //! Private constructor for test infrastructure (no backend initialization)
    RadiationModel(helios::Context *context_a, bool skip_backend_init);

    //! Create a RadiationModel with a caller-supplied backend
    /**
     * Allows the test suite to inject a shared VulkanDevice, working around an NVIDIA driver
     * bug that fails after repeated vkCreateInstance/vkDestroyInstance cycles in one process.
     *
     * \param[in] context Helios context
     * \param[in] backend Pre-initialized backend to use
     * \return RadiationModel instance with the injected backend (uses move semantics)
     */
    static RadiationModel createWithBackend(helios::Context *context, std::unique_ptr<helios::RayTracingBackend> backend);

    //! Helper function to export color correction matrix to XML file
    void exportColorCorrectionMatrixXML(const std::string &file_path, const std::string &camera_label, const std::vector<std::vector<float>> &matrix, const std::string &source_image_path, const std::string &colorboard_type, float average_delta_e);

    //! Helper function to load color correction matrix from XML file
    std::vector<std::vector<float>> loadColorCorrectionMatrixXML(const std::string &file_path, std::string &camera_label_out);

    //! Test helper: Build geometry data and return primitive count
    size_t testBuildGeometryData();

    //! Test helper: Get backend pointer for direct testing
    helios::RayTracingBackend *getBackend();

    //! Test helper: Get geometry data reference
    helios::RayTracingGeometry &getGeometryData();

    //! Test helper: Get material data reference
    helios::RayTracingMaterial &getMaterialData();

    //! Test helper: Get source data reference
    std::vector<helios::RayTracingSource> &getSourceData();

    //! Test helper: Build all backend data
    void testBuildAllBackendData();

    //! Query GPU memory available via backend abstraction layer
    void queryBackendGPUMemory() const;

protected:
    //! Flag to determine if status messages are output to the screen
    bool message_flag;

    //! Reduce the diffuse rays per primitive in later scattering iterations (see enableScatteringRayReduction())
    bool scattering_ray_reduction = true;

    //! 1 when some primitive has a surface layer, whose reflection lobe of the direct radiation is evaluated from the direct flux reaching it (see RayTracingMaterial::specular_reflection_enabled)
    uint specular_reflection_mode = 0;

    //! Diffuse sky radiation is applied to rays leaving the domain below the horizon (see enableBelowHorizonDiffuseRadiation())
    bool below_horizon_diffuse_enabled = false;

    //! Pointer to the context
    helios::Context *context;

    CameraCalibration *cameracalibration;
    bool calibration_flag = false;

    //! Helper function to get current date and time as string
    std::string getCurrentDateTime();

    //! Draw the random seed for one ray-tracing launch from the Context's random generator
    /**
     * Drawing from the Context generator makes the ray tracer reproducible whenever the Context has been seeded with Context::seedRandomGenerator(), consistent with the other stochastic plug-ins. Each launch draws a new seed so that successive launches (e.g., scattering iterations) are not correlated.
     * \return Seed passed to the backend through RayTracingLaunchParams::random_seed
     */
    [[nodiscard]] uint drawLaunchSeed();

    //! Pointers to current primitive geometry
    std::vector<uint> primitiveID;


    // --- Radiation Band Variables --- //

    std::map<std::string, RadiationBand> radiation_bands;

    //! Global diffuse spectrum applied to all bands (set via setDiffuseSpectrum)
    std::vector<helios::vec2> global_diffuse_spectrum;

    //! Label for global diffuse spectrum in Context global data
    std::string global_diffuse_spectrum_label = "none";

    //! Cached version number of global diffuse spectrum for change detection
    uint64_t global_diffuse_spectrum_version = 0;

    std::map<std::string, bool> scattering_iterations_needed;

    // --- Solar-induced fluorescence (SIF) v2 — Fluspect-B-based --- //

    //! Per-primitive per-band SIF source emission on the top face (W/m²). Outer key:
    //! emission band label. Inner key: primitive UUID. Populated by computeSIFEmission;
    //! consumed by the emission loop in runBand() to override Stefan–Boltzmann.
    std::map<std::string, std::unordered_map<uint, float>> sif_emission_buffer;

    //! Per-primitive per-band SIF source emission on the bottom face (W/m²). Matches
    //! sif_emission_buffer in layout; distinguished so two-sided leaves can emit different
    //! spectra from each face (Fluspect-B's backward matrix from the face that received the excitation).
    std::map<std::string, std::unordered_map<uint, float>> sif_emission_buffer_bottom;

    //! Set of user-defined emission band labels that should source their flux from
    //! Fluspect-B. Populated by addSIFCamera from each camera's emission-band list.
    std::set<std::string> sif_emission_bands;

    //! Per-band excitation bin width in nm. Each SIF emission band has one
    //! authoritative bin width — the one from the first camera that flagged it.
    //! Re-flagging the same band with a different bin width is an error.
    std::map<std::string, float> sif_band_bin_width;

    //! Labels of cameras registered via addSIFCamera (for isSIFCamera queries).
    std::set<std::string> sif_cameras;

    //! Fluspect-B cache key: biochemistry global-data label + excitation bin width.
    //! The label is the authoritative identity (many primitives share one); excitation
    //! bin width can vary across cameras, and each combination needs its own kernel.
    struct FluspectCacheKey {
        std::string biochem_label;
        float excitation_step_nm;
        bool operator==(const FluspectCacheKey &o) const noexcept;
    };
    struct FluspectCacheKeyHash {
        std::size_t operator()(const FluspectCacheKey &k) const noexcept;
    };
    //! Cached Fluspect-B kernels, reused across leaves with identical biochemistry.
    std::unordered_map<FluspectCacheKey, helios::FluspectKernel, FluspectCacheKeyHash> fluspect_cache;
    //! Biochemistry (the first 10 Fluspect-B fields) each cached kernel was computed from; a kernel is reused only while its label still holds these values.
    std::unordered_map<FluspectCacheKey, std::vector<float>, FluspectCacheKeyHash> fluspect_cache_biochem;
    //! Lazy-loaded Optipar coefficients (loaded on first SIF dispatch).
    helios::FluspectOptipar fluspect_optipar;
    bool fluspect_optipar_loaded = false;

    //! Per-unique excitation bin-width: auto-generated band labels + per-leaf fluorescence emission computed from them.
    struct ExcitationSet {
        float bin_width_nm;
        uint scattering_depth = 0; //!< Max requested by any bound SIF camera
        std::vector<std::string> band_labels; //!< Internal labels like "_SIF_exc_10_400_410"
        std::vector<float> band_min_nm; //!< wavelength_min of each band
        std::vector<float> band_max_nm; //!< wavelength_max of each band
        //! Band SIF emission of each leaf per unit fluorescence yield (W/m^2; x = top face, y = bottom face), computed from the incident excitation flux on each face when the bands were
        //! run. Outer key: emission band bound to this bin width. Inner key: primitive UUID of every leaf with 'fluspect_spectrum' data.
        std::map<std::string, std::unordered_map<uint, helios::vec2>> base_emission;
        //! Biochemistry labels ('fluspect_spectrum' values) of the leaves when base_emission was computed, and the global-data version of each at that time
        std::vector<std::pair<std::string, uint64_t>> biochem_label_versions;
        //! Index into biochem_label_versions of each leaf's biochemistry label when base_emission was computed. Key: primitive UUID.
        std::unordered_map<uint, uint> leaf_biochem_label;
        //! Whether the ray-trace for this set has already run in the current dispatch.
        bool populated = false;
    };
    //! Keyed by rounded bin width (to 5 decimals). Created on demand by addSIFCamera.
    std::map<float, ExcitationSet> excitation_sets;

    //! Steady-state fluorescence quantum yield from the van der Tol et al. (2014) rate-coefficient model.
    /**
     * \param[in] electron_transport_ratio Relative light saturation Ja/Je written by the photosynthesis model, where Ja is the electron transport used by
     * carbon metabolism and Je its light-limited potential. Expected in [0,1]; 1 in the dark.
     * \param[in] T_leaf_K Leaf temperature in Kelvin.
     * \return Phi_F = K_F / (K_F + K_D + K_N) * (1 - Phi_P), with Phi_P = Phi_P0 * Ja/Je and K_N from Eq. 19 of the paper (unstressed parameter set).
     */
    static float calculateFluorescenceYield(float electron_transport_ratio, float T_leaf_K);

    //! Ensure Optipar coefficients are loaded (idempotent).
    void ensureFluspectOptiparLoaded();

    //! Get or compute the Fluspect-B kernel for a primitive's leaf biochemistry, caching the result.
    /**
     * Reads Cab/Cca/Cw/Cdm/Cs/Cant/Cp/Cbc/N/V2Z/fqe primitive data (defaults applied for
     * missing values). Returns a pointer to the cached kernel or nullptr if the primitive
     * has no leaf biochemistry suitable for fluorescence (e.g., no Cab set).
     */
    const helios::FluspectKernel *getOrComputeFluspectKernel(uint UUID, float excitation_step_nm);

    //! Auto-generate (or look up) an excitation set for a given bin width.
    /**
     * Creates radiation bands "_SIF_exc_<binwidth>_<minnm>_<maxnm>" covering 400-750 nm
     * if the set doesn't already exist. Returns a reference to the set.
     */
    ExcitationSet &ensureExcitationSet(float bin_width_nm, uint scattering_depth = 0);

    //! Fill ExcitationSet::base_emission at the end of the launch that ran the set's excitation bands, then clear their internal radiation_flux_<band> primitive data.
    /**
     * The excitation flux incident on each leaf is recovered from its radiation_flux_<band> primitive data (divided by the leaf's absorptance at scattering depth 1 or more), and split
     * between the faces in proportion to the absorbed flux that arrived on each face.
     * \param[inout] exc Excitation set whose bands were all part of the launch.
     * \param[in] launch_band_labels Labels of the launched bands, in launch slot order.
     * \param[in] radiation_in Absorbed flux read back from the ray tracer [primitive][launch slot].
     * \param[in] radiation_in_top Absorbed flux that arrived on the top face [primitive][launch slot].
     */
    void populateExcitationSet(ExcitationSet &exc, const std::vector<std::string> &launch_band_labels, const std::vector<float> &radiation_in, const std::vector<float> &radiation_in_top);

    //! Run ray tracing for all auto-generated excitation bands in all excitation sets that
    //! have not yet been populated this dispatch, filling each set's base_emission.
    void runExcitationBands();

    //! Discard the per-leaf emission of every excitation set, so that the excitation bands are traced again by the next dispatch that needs them.
    /**
     * Called whenever the light reaching the leaves may have changed: a source moved or changed strength, or the geometry was rebuilt.
     */
    void invalidateExcitationSets();

    //! Set the flux of every source in every excitation band from the source's current spectrum.
    /**
     * The excitation bands are given an explicit source flux when they are created. This refreshes it at each dispatch, so that a source
     * spectrum rescaled or replaced afterwards reaches the excitation bands. Sources without a spectrum are left as they are.
     */
    void updateExcitationBandSourceFluxes();

    //! Whether an excitation set holds emission for an emission band and every leaf that currently has 'fluspect_spectrum' data, computed from the leaf's current biochemistry label and values.
    [[nodiscard]] bool isExcitationEmissionCurrent(const ExcitationSet &exc, const std::string &emission_band) const;

    //! For each primitive with leaf biochemistry, scale its per-face emission from the excitation set by Φ_F × fqe and write it to
    //! sif_emission_buffer / sif_emission_buffer_bottom. Re-runs the excitation bands if the set has no emission for this band or for a leaf.
    /**
     * \param[in] emission_band Target SIF emission band label. Must be in sif_emission_bands.
     */
    void computeSIFEmission(const std::string &emission_band);

    // --- radiation source variables --- //

    std::vector<RadiationSource> radiation_sources;

    // --- Camera Variables --- //

    //! Radiation cameras
    std::map<std::string, RadiationCamera> cameras;

    //! Camera metadata for JSON export
    std::map<std::string, CameraMetadata> camera_metadata;

    //! Set of cameras with metadata JSON writing enabled
    std::set<std::string> metadata_enabled_cameras;


    //! Storage for spectral interpolation configurations
    struct SpectrumInterpolationConfig {
        std::unordered_set<uint> primitive_UUIDs; // Primitive UUIDs to apply this config to
        std::unordered_set<uint> object_IDs; // Object IDs to apply this config to
        std::vector<std::string> spectra_labels; // Global data labels for spectra
        std::vector<float> mapping_values; // Values corresponding to each spectrum
        std::string query_data_label; // Primitive/object data to query (e.g., "age")
        std::string target_data_label; // Primitive data to set (e.g., "reflectivity_spectrum")
    };

    std::vector<SpectrumInterpolationConfig> spectrum_interpolation_configs;

    std::vector<helios::vec2> generateGaussianCameraResponse(float FWHM, float mu, float centrawavelength, const helios::int2 &wavebandrange);

    // --- Constants and Defaults --- //

    //! Stefan-Boltzmann Constant
    float sigma = 5.6703744E-8;

    //! Default primitive reflectivity
    float rho_default;

    //! Default primitive transmissivity
    float tau_default;

    //! Default primitive emissivity
    float eps_default;

    //! Default primitive attenuation coefficient
    float kappa_default;

    //! Default primitive scattering coefficient
    float sigmas_default;

    //! Default primitive temperature
    float temperature_default;

    //! Default number of rays to be used in direct radiation model.
    size_t directRayCount_default;

    //! Default number of rays to be used in diffuse radiation model.
    size_t diffuseRayCount_default;

    //! Default diffuse radiation flux
    float diffuseFlux_default;

    //! Default minimum energy for scattering
    float minScatterEnergy_default;

    //! Default scattering depth
    uint scatteringDepth_default;

    // --- Functions --- //

    //! Creates OptiX context and creates all associated variables, buffers, geometry, acceleration structures, etc. needed for radiation ray tracing.
    void initializeOptiX();

    //! Sets radiative properties for all primitives
    /** DEPRECATED: This function is no longer required - material properties are automatically rebuilt from the Context on every call to runBand().
        Handles per-band values, spectrum-based material loading (integrated once per unique spectrum) and camera spectral response weighting,
        and uploads the result to the ray-tracing backend.
        \note This is a private method called automatically - users should not call this directly.
    */
    void updateRadiativeProperties();

    //! Whether the radiative properties that updateRadiativeProperties() last built still hold
    /**
     * runBand() rebuilds the radiative properties only when this is false, since rebuilding reads the data of every primitive.
     * They hold as long as nothing they were computed from has changed: the primitive data they are read from (by
     * Context::getPrimitiveDataRevision(), so that primitive data written by this and other plug-ins as output does not
     * count), the object data naming default spectra, materials and their data, spectral textures, the global data of every spectrum used, the geometry, and the
     * bands, sources and cameras of the model (see radiativePropertyModelState()). With spectrum interpolation set up
     * (interpolateSpectrumFromPrimitiveData() or interpolateSpectrumFromObjectData()), which reads object data that has
     * no revision, they are rebuilt on every call.
     * \return True if the radiative properties need not be rebuilt
     */
    [[nodiscard]] bool radiativePropertiesAreCurrent() const;

    //! Everything in the model itself that the radiative properties are computed from, as a string of bytes
    /**
     * Two states are equal exactly when updateRadiativeProperties() would compute the same properties from the same Context.
     * The fluxes of the sources and the sky enter only as far as the properties depend on them: which of them are zero in each
     * band, and, in a band where those with flux differ in spectrum, their shares of the band's flux, which weight the
     * reflectivity and transmissivity of diffuse and scattered radiation. Fluxes that change from one time step to the next
     * therefore leave the state as it is in a band where the sources and the sky have the same spectrum or none.
     */
    [[nodiscard]] std::string radiativePropertyModelState() const;

    //! Record the model state and the Context revisions that the radiative properties were just built from (see radiativePropertiesAreCurrent())
    void recordRadiativePropertyInputs();

    //! Labels of all primitive data that updateRadiativeProperties() reads for the current bands
    [[nodiscard]] std::vector<std::string> radiativePropertyDataLabels() const;

    //! Spectrum that weights reflectivity and transmissivity spectra for one weighting contributor in a band
    /**
     * The contributors are each radiation source, then the sky diffuse radiation, then a spectrally flat weighting. A
     * contributor without a spectrum is spectrally flat, which an empty spectrum stands for.
     * \param[in] contributor Index of the contributor: a source ID, the number of sources for the sky, or one more for the flat weighting
     * \param[in] band Band the spectrum weights
     */
    [[nodiscard]] const std::vector<helios::vec2> &weightingSpectrum(uint contributor, const RadiationBand &band) const;

    //! Flux in a band of each weighting contributor that carries radiation: each source, then the sky diffuse radiation
    [[nodiscard]] std::vector<float> weightingContributorFluxes(const std::string &band_label) const;

    //! Assigns the specular surface layers ("specular_roughness", "specular_n" and "specular_n_<band>" material or primitive data)
    /**
     * Builds the surface models and their albedo tables in material_data (surface_model_band_table, surface_layer_tables). The model is part of
     * a primitive's optical row; updateRadiativeProperties() converts each row with a layer to its body's values.
     * \param[in,out] warnings Aggregator for warnings about parameters set on both a primitive and its material
     * \return Surface model of each primitive, by position: 0 for none, m > 0 for model m - 1
     */
    std::vector<uint32_t> assignSurfaceModels(helios::WarningAggregator &warnings);

    //! Read a surface-layer parameter of a primitive, such as "specular_roughness": the value in its material if the material has it (material data take precedence, as elsewhere in Helios), otherwise its primitive data
    /**
     * \param[in] UUID Primitive to read.
     * \param[in] label Label of the parameter.
     * \param[out] value The parameter's value, if it is set.
     * \param[in,out] warnings [optional] Aggregator that records a primitive value shadowed by the material's.
     * \return Whether the parameter is set.
     */
    bool readSurfaceLayerParameter(uint UUID, const std::string &label, float &value, helios::WarningAggregator *warnings) const;

    //! Albedo table of the surface layer of the primitive at position u in global band b, or nullptr if it has none there (see helios::computeSurfaceLayerAlbedoTable())
    [[nodiscard]] const float *surfaceLayerTable(size_t u, size_t b_global) const;

    //! Compute the sky a camera sees in each launched band
    /**
     * With the Prague sky model (SolarPosition::updatePragueSkyModel(), which sets the "prague_sky_valid" and "prague_sky_spectral_params" global data),
     * the sky is the Prague spectral sky radiance integrated over the camera's spectral response. Otherwise it is the diffuse sky that lights the scene:
     * the band's diffuse flux (setDiffuseRadiationFlux()) spread over the band's angular distribution, weighted as the camera weights diffuse light
     * reflected by a white surface, so that a white surface under the sky looks as bright as the sky. Emission bands are not handled here.
     *
     * \param[in] band_labels Labels for all bands to be launched
     * \param[in] camera Camera being traced; the sky is weighted by this camera's own spectral responses
     * \param[in] camera_index Index of the camera in the cameras map, for its white references
     * \param[in] diffuse_rays_launched Whether diffuse rays were traced in this run. If not, no diffuse light reached the scene and, without the Prague model, the sky is black.
     * \param[out] camera_sky_radiance Base sky radiance for each band, defined so that the camera miss programs' product camera_sky_radiance * evaluateDiffuseAngularDistribution(..., sky_pattern_params)
     * is the sky radiance (W/m²/sr). Zero for bands the camera does not render.
     * \param[out] sky_pattern_params Prague angular sky parameters for each band (circumsolar strength, circumsolar width, horizon brightness, normalization), averaged over this camera's response; zero
     * for the diffuse sky, whose angular distribution the miss programs take from the band's diffuse parameters. They must be uploaded together with camera_sky_radiance.
     * \note With the Prague model, a band with a uniform camera response must have wavelength bounds
     */
    void computeCameraSky(const std::vector<std::string> &band_labels, const RadiationCamera &camera, uint camera_index, bool diffuse_rays_launched, std::vector<float> &camera_sky_radiance, std::vector<helios::vec4> &sky_pattern_params) const;

    //! The red, green and blue bands of a camera, identified from their spectral responses or else their names (see \ref RadCamRGBBands)
    /**
     * \param[in] camera Camera whose bands are identified
     * \param[out] not_rgb_reason Empty if the camera is an RGB camera, or is plainly not meant to be one (e.g. a multispectral camera with no visible bands); otherwise why a camera that looks like an
     * RGB camera (camera type "rgb", exactly three bands, or bands named red, green and blue) is not treated as one, for a warning
     * \return The {red, green, blue} band labels; empty if the camera is not an RGB camera
     * \note Raises an error if the bands named red, green and blue have spectral responses of three different colours that do not match their names (e.g. the red and blue responses swapped).
     */
    [[nodiscard]] std::vector<std::string> cameraRGBBands(const RadiationCamera &camera, std::string &not_rgb_reason) const;

    //! Spectra the colour correction matrices are fitted on, resampled to a common 1 nm grid; loaded on first use and kept for the life of the model
    struct ColorCorrectionTrainingData {
        std::vector<float> wavelengths; //!< 300-830 nm in 1 nm steps
        std::vector<float> illuminant; //!< CIE D65
        std::vector<float> xbar, ybar, zbar; //!< CIE 1931 2-degree colour-matching functions
        std::vector<std::vector<float>> reflectances; //!< Colour-board, leaf, soil, bark and fruit reflectance spectra shipped with the plug-in (not the leaf transmittance spectra)
    };
    mutable std::unique_ptr<ColorCorrectionTrainingData> color_correction_training;

    //! Load the colour correction training spectra (once) into color_correction_training
    const ColorCorrectionTrainingData &colorCorrectionTrainingData() const;

    //! Colorimetric linear sRGB of a reflectance spectrum lit by CIE illuminant D65, for the CIE 1931 2-degree observer, scaled so that a perfect white has Y = 1
    /**
     * The same definition of a surface's true colour as the colour correction matrices are fitted to (see getCameraColorCorrectionMatrix()).
     * \param[in] reflectance Reflectance spectrum (wavelength in nm, reflectance as a fraction)
     * \return Linear sRGB; components may lie outside [0, 1] for colours outside the sRGB gamut
     */
    [[nodiscard]] helios::vec3 colorimetricLinearSRGB(const std::vector<helios::vec2> &reflectance) const;

    //! Colour correction matrix of a camera from its spectral responses (see getCameraColorCorrectionMatrix()), row-major 3x3; empty, with the reason in undefined_reason, if the camera has none
    [[nodiscard]] std::vector<float> computeColorCorrectionMatrix(const RadiationCamera &camera, std::string &undefined_reason) const;

    //! Raise an error if a camera's image is incomplete: processed once, then some but not all of its bands rendered again (RadiationCamera::bands_rendered_since_processing)
    /**
     * \param[in] camera_label Label of an existing camera
     * \param[in] caller Name of the calling method, for the error message
     */
    void requireCompleteCameraImage(const std::string &camera_label, const std::string &caller) const;

    //! Apply the automatic colour correction to a camera's complete image: colour correction "auto" and spectral responses for its red, green and blue bands
    /**
     * \param[in,out] camera Camera whose image is corrected
     * \param[in] rgb_bands The camera's red, green and blue bands, from cameraRGBBands()
     * \param[in] not_rgb_reason Why the camera is not treated as an RGB camera, from cameraRGBBands(); reported as a warning once the camera's image is complete
     */
    void applyAutomaticColorCorrection(RadiationCamera &camera, const std::vector<std::string> &rgb_bands, const std::string &not_rgb_reason) const;

    //! Apply the sensor atmosphere enabled with enableCameraAtmosphere() to the pixel data of the bands just traced for a camera
    /**
     * \param[in,out] camera Camera whose pixel data is converted.
     * \param[in] launched_band_labels Bands traced in the current runBand() call.
     */
    void applyCameraAtmosphere(RadiationCamera &camera, const std::vector<std::string> &launched_band_labels);

    //! Apply the thermal sensor atmosphere to the pixel data of one emission band of a camera
    /**
     * Each pixel's in-band radiance is converted to a brightness temperature; the radiance of a blackbody at that temperature is transmitted through the atmosphere wavelength by wavelength and integrated over the band with
     * the camera's spectral response, and the upwelling radiance integrated with the same response is added.
     * \param[in,out] camera Camera whose pixel data is converted.
     * \param[in] band Label of the emission band.
     */
    void applyCameraThermalAtmosphere(RadiationCamera &camera, const std::string &band);

    //! Wavelengths and trapezoidal weights for integrating over a band, weighted by a spectral response
    /**
     * The grid holds the band bounds and every wavelength of the given spectra and the response that lies between them, with steps subdivided to at most 10 nm, which integrates the Planck spectrum to better
     * than 1e-4 by the trapezoidal rule. Each weight is the trapezoidal weight times the response there; the response is zero outside its tabulated range, and 1 everywhere if it is empty.
     * \param[in] bounds Band bounds (nm).
     * \param[in] spectra Spectra whose wavelengths are added to the grid.
     * \param[in] response Spectral response (empty for a uniform response of 1).
     * \param[out] wavelengths Grid wavelengths (nm).
     * \param[out] weights Weight of each grid wavelength (nm).
     */
    //! The type of a camera as its images are processed
    /**
     * A camera from the camera library has the type given there. A camera without one (added with addRadiationCamera()) is a thermal camera if every one of its bands has emission enabled and
     * wavelength bounds starting at 3000 nm or above, so that its images are not exposed or processed as an RGB camera's would be; otherwise its type is empty, and inferred from its number of bands
     * where needed. Bands without bounds do not count, since emission is enabled by default and is often left enabled in visible bands.
     * \param[in] camera The camera.
     * \return "rgb", "spectral", "thermal", or empty.
     */
    [[nodiscard]] std::string effectiveCameraType(const RadiationCamera &camera) const;

    static void bandIntegrationGrid(const helios::vec2 &bounds, const std::vector<const std::vector<helios::vec2> *> &spectra, const std::vector<helios::vec2> &response, std::vector<float> &wavelengths, std::vector<float> &weights);

    //! Spectral response of a camera band, or an empty vector if the band has no response spectrum (a uniform response of one)
    /**
     * \param[in] camera Camera.
     * \param[in] band Label of the band.
     * \return Response spectrum as (wavelength in nm, response) pairs.
     */
    [[nodiscard]] std::vector<helios::vec2> loadCameraBandResponse(const RadiationCamera &camera, const std::string &band);

    //! Update Prague sky model angular parameters for general diffuse radiation
    /**
     * \param[in] band_labels Labels for all bands to be launched
     * \note Reads Prague spectral parameters from Context global data (set by SolarPosition plugin)
     * \note Skips bands where power-law extinction is already set (priority 1)
     * \note Skips bands with emission enabled, and bands whose spectrum does not overlap the Prague wavelengths, clearing their parameters (isotropic distribution used)
     * \note If Prague data unavailable, parameters remain at zero (isotropic distribution used)
     */
    void updatePragueParametersForGeneralDiffuse(const std::vector<std::string> &band_labels);

    //! Load Context global data corresponding to spectral data
    /**
     * \param[in] global_data_label Label for global data containing spectral data
     * \return Vector of vec2 data containing spectral data (.x is wavelength in nanometers, .y is the spectral value)
     */
    std::vector<helios::vec2> loadSpectralData(const std::string &global_data_label) const;

    /// void updateFluxesFromSpectra( uint SourceID );


    void buildLightModelGeometry(uint sourceID);

    void buildCameraModelGeometry(const std::string &cameralabel);

    void updateLightModelPosition(uint sourceID, const helios::vec3 &delta_position);

    void updateCameraModelPosition(const std::string &cameralabel);

    //! Build camera launch parameters from camera settings
    /**
     * @brief Build camera launch parameters from camera settings
     * @param camera Camera configuration
     * @param camera_id Camera index
     * @param antialiasing_samples Antialiasing sample count
     * @param tile_resolution Tile resolution (or full resolution if no tiling)
     * @param tile_offset Tile offset (0,0 if no tiling)
     * @return Launch parameters struct ready for backend
     */
    helios::RayTracingLaunchParams buildCameraLaunchParams(const RadiationCamera &camera, uint camera_id, uint antialiasing_samples, const helios::int2 &tile_resolution, const helios::int2 &tile_offset);

    //! Compute camera tiles for large renders
    /**
     * @brief Compute camera tiles for large renders
     * @param camera Camera to tile
     * @param maxRays Maximum rays per launch
     * @return Vector of tiles (single tile if no tiling needed)
     */
    std::vector<CameraTile> computeCameraTiles(const RadiationCamera &camera, size_t maxRays);

    //! Build backend-agnostic geometry data from Context primitives
    /**
     * Extracts geometry from the specified Context primitives and populates geometry_data structure.
     * This data can then be uploaded to the backend via backend->updateGeometry().
     * \param[in] UUIDs Vector of primitive UUIDs to include in the geometry
     */
    void buildGeometryData(const std::vector<uint> &UUIDs);

    //! Extract texture mask and UV data for all primitives
    /**
     * Iterates through primitives with transparency textures, extracts mask data
     * and UV coordinates, and populates the texture-related fields in geometry_data.
     * Called internally by buildGeometryData().
     */
    void buildTextureData();

    //! Build backend-agnostic source data from radiation_sources
    void buildSourceData();

    //! UUIDs for source 3D object models (for visualization). Key is the source ID, value is a vector of UUIDs for the source model.
    std::map<uint, std::vector<uint>> source_model_UUIDs;
    //! UUIDs for camera 3D object models (for visualization). Key is the camera label, value is a vector of UUIDs for the camera model.
    std::map<std::string, std::vector<uint>> camera_model_UUIDs;

    /* Backend abstraction layer */

    //! Ray tracing backend
    std::unique_ptr<helios::RayTracingBackend> backend;

    //! Backend-agnostic geometry data (built from Context, uploaded to backend)
    helios::RayTracingGeometry geometry_data;

    //! Backend-agnostic material data (built from Context, uploaded to backend)
    helios::RayTracingMaterial material_data;

    //! For each primitive position with a spectral texture, the fraction of its opaque area in each class of its class map (class, fraction), as the backends sample the class map; empty for a primitive without one. Built with the geometry, since it
    //! depends only on the class map and the (u,v) coordinates.
    //! Primitives that share a class map and (u,v) coordinates share one set of fractions, and no per-primitive storage is allocated until a primitive has a spectral texture.
    class ClassFractionTable {
    public:
        using Fractions = std::vector<std::pair<uint16_t, float>>;

        //! Empty the table for a geometry of `count` primitive positions
        void reset(size_t count) {
            primitive_count = count;
            std::vector<uint32_t>().swap(set_of_position);
            sets.clear();
        }

        //! Store a set of fractions, returning its index for assign()
        uint32_t addSet(const Fractions &fractions) {
            sets.push_back(fractions);
            return uint32_t(sets.size() - 1);
        }

        //! Give the primitive at `position` the set at index `set`
        void assign(size_t position, uint32_t set) {
            if (set_of_position.empty()) {
                set_of_position.assign(primitive_count, NO_SET);
            }
            set_of_position.at(position) = set;
        }

        //! The fractions of the primitive at `position`; empty for a primitive without a spectral texture
        [[nodiscard]] const Fractions &at(size_t position) const {
            static const Fractions no_fractions;
            if (set_of_position.empty() || set_of_position.at(position) == NO_SET) {
                return no_fractions;
            }
            return sets[set_of_position[position]];
        }

        //! Bytes of host memory held by the table (capacities, counting each set's fractions)
        [[nodiscard]] size_t hostBytes() const {
            size_t bytes = set_of_position.capacity() * sizeof(uint32_t) + sets.capacity() * sizeof(Fractions);
            for (const Fractions &set: sets) {
                bytes += set.capacity() * sizeof(typename Fractions::value_type);
            }
            return bytes;
        }

    private:
        static constexpr uint32_t NO_SET = UINT32_MAX;
        size_t primitive_count = 0;
        std::vector<uint32_t> set_of_position;
        std::vector<Fractions> sets;
    };
    ClassFractionTable spectral_class_fractions;

    //! The class fractions of the last geometry build, by class map file and then by a primitive's (u,v) coordinates (u0, v0, u1, v1, ...)
    /**
     * Computing them clips each primitive against every texel under it, which dominates a rebuild of a scene with many textured
     * primitives, while it depends only on the class map, which the Context reads once per file and never changes, and the (u,v)
     * coordinates. Kept from one build to the next, so that a rebuild after only some primitives moved does not repeat it. Each
     * build keeps only the entries it used, so the cache holds no more than the current geometry needs.
     */
    std::map<std::string, std::map<std::vector<float>, std::vector<std::pair<uint16_t, float>>>> class_fraction_cache;

    //! File of each class map in geometry_data.class_map_sizes, to check that a primitive's class map is the one its geometry was built with
    std::vector<std::string> spectral_class_map_files;

    //! Normal map of a material as it was when the geometry was last built
    struct NormalMapBuildKey {
        std::string file;
        helios::NormalMapKind kind = helios::NORMAL_MAP_NONE;
        float strength = 1.f;
        bool flip_green = false;
    };

    //! The distinct normal maps (file, kind, strength, flip) primitives had in the last geometry build
    std::vector<NormalMapBuildKey> normal_map_build_keys;

    //! Index in normal_map_build_keys of each primitive's map (by position) in the last geometry build, or UINT_MAX; empty when no primitive had one
    std::vector<uint> normal_map_build_key_index;

    //! Raise an error if a primitive's normal map differs from the one it had when the geometry was last built
    /**
     * \param[in] UUIDs Primitives of the geometry, in position order
     */
    void checkNormalMapsCurrent(const std::vector<uint> &UUIDs) const;

    //! Two-sided flag a primitive is given in the geometry
    /**
     * Its material's or its "twosided_flag" primitive data (0 one-sided, 1 two-sided, 2 transparent), or 3 (invisible) when its
     * "invisibility_flag" primitive data is 1; raises an error for any other value of "invisibility_flag".
     * \param[in] UUID Primitive
     * \return Two-sided flag as stored in the geometry
     */
    [[nodiscard]] char geometryTwosidedFlag(uint UUID) const;

    //! Raise an error if a primitive's two-sided or invisibility flag differs from the one it had when the geometry was last built
    /**
     * \param[in] UUIDs Primitives of the geometry, in position order
     */
    void checkTwosidedFlagsCurrent(const std::vector<uint> &UUIDs) const;

    //! Outgoing radiation of each class of each primitive with a spectral texture, as one camera sees it
    /**
     * \param[in] spectral_incident Radiation reaching each face of each primitive, per [face][source slot][primitive][launch band], accumulated over the launches
     * \param[in] emitted_flux Radiation emitted by each face of each primitive, per [face][primitive][launch band], which every class of the primitive sends out
     * \param[in] camera Index of the camera, whose camera-weighted palette values are used
     * \param[in] band_launch_flag Which global bands are launched
     * \param[out] class_flux_offset First class-flux slot of each primitive, or UINT32_MAX (see RayTracingBackend::uploadSpectralCameraFlux())
     * \param[out] class_flux Outgoing radiation per [face][class-flux slot][launch band]
     * \param[in] omit_normal_map_direct Leave out the sources' direct radiation (source slots below the source count) of normal-mapped primitives, which the camera then shades per hit point
     */
    void computeSpectralCameraFlux(const std::vector<float> &spectral_incident, const std::vector<float> &emitted_flux, uint camera, const std::vector<char> &band_launch_flag, bool omit_normal_map_direct, std::vector<uint32_t> &class_flux_offset,
                                   std::vector<float> &class_flux) const;

    //! Per band label, the first reason the last updateRadiativeProperties() could not weight a primitive's reflectivity/transmissivity spectrum in that band
    /**
     * Raised by runBand() only when the band is run, so a problem in a band that is not being run does not stop the others.
     */
    std::map<std::string, std::string> spectral_weighting_errors;

    //! Backend-agnostic source data (built from radiation_sources, uploaded to backend)
    std::vector<helios::RayTracingSource> source_data;


    //! Flag indicating whether geometry has been built
    bool isgeometryinitialized = false;

    //! True if the last updateGeometry() call built an explicit user-specified subset of primitives
    /**
     * When set, runBand() will not automatically rebuild the acceleration structure in response to
     * Context geometry changes, because doing so would silently discard the user's chosen subset.
     */
    bool isgeometrysubset = false;

    //! Number of Context primitives that existed when geometry was last built
    /**
     * Compared against the current Context primitive count to detect geometry added or deleted
     * since the last build. \sa needsGeometryRebuild()
     */
    size_t geometry_build_primitive_count = 0;

    //! Context shape revision when geometry was last built
    /**
     * Compared against Context::getShapeRevision() to detect primitives moved, reshaped, re-textured, or deleted since the
     * last build. \sa needsGeometryRebuild()
     */
    uint64_t geometry_build_shape_revision = 0;

    //! Determine whether the acceleration structure is stale with respect to the Context
    /**
     * Returns true if geometry has never been built, or if primitives have been added to, deleted
     * from, or changed shape in the Context since the last build (see Context::getShapeRevision()).
     * Always returns false when the last build was an explicit user-specified subset.
     * \return True if updateGeometry() should be re-run before tracing
     */
    [[nodiscard]] bool needsGeometryRebuild() const;

    //! Periodic boundary condition flags (x, y)
    helios::vec2 periodic_flag;

    //! x-extent (min, max) of the periodic boundary faces, i.e. the domain bounding box plus its padding; the period in x is its width
    helios::vec2 periodic_xbounds;

    //! y-extent (min, max) of the periodic boundary faces, i.e. the domain bounding box plus its padding; the period in y is its width
    helios::vec2 periodic_ybounds;

    //! UUIDs of the primitives excluded from the periodic boundary condition, which exist only in the central copy of the domain
    std::vector<uint> periodic_excluded_UUIDs;

    //! Per primitive position: whether what the direct launch deposited in the cameras' outgoing radiation is removed exactly before they read it, because they shade that direct radiation per hit
    //! point (normal-mapped primitives) or per pixel (every primitive but a translucent cover when primitives are excluded from the periodic boundary). Set by runBand().
    std::vector<bool> camera_direct_removed_exactly;

    //! Whether cameras evaluate the direct radiation of every primitive (but a translucent cover) per pixel sample, which they do when primitives are excluded from the periodic boundary
    [[nodiscard]] bool cameraDirectPerPixelForAll() const;

    //! Whether the primitive at a position in the ray-tracing geometry is excluded from the periodic boundary (see enforcePeriodicBoundary())
    [[nodiscard]] bool excludedFromPeriodicBoundary(size_t position) const;

    //! Whether the direct radiation the direct launch deposited in the cameras' outgoing radiation of the primitive at this position is removed exactly (see camera_direct_removed_exactly)
    [[nodiscard]] bool cameraDirectRemovedExactly(size_t position) const;

    //! Whether the primitive at this position is a translucent cover (glass) in every launched band, as the backends decide it
    [[nodiscard]] bool coverInAllLaunchedBands(size_t position, const std::vector<char> &band_launch_flag) const;

    //! Number of periodic copies of the domain on each side of the central one in x and y; -1 for no limit
    helios::int2 periodic_max_repeats;

    //! Periodic boundary flags (x, y) for the boundary string given to enforcePeriodicBoundary(); raises an error for an unknown string
    [[nodiscard]] static helios::vec2 parsePeriodicBoundary(const std::string &boundary);

    //! The UUIDs given to enforcePeriodicBoundary() to exclude from the periodic boundary, sorted and without duplicates; raises an error for a primitive that does not exist
    [[nodiscard]] std::vector<uint> validatePeriodicExcludedUUIDs(const std::vector<uint> &excluded_UUIDs) const;

    //! Give the primitives of a leaf class map that are on the default spectra of their species the spectra of its classes, for \ref applySpectralClassMaps()
    /**
     * \param[in] class_map_file Path of the class map, as the primitives carry it
     * \param[in] class_count Number of classes it defines
     * \param[in] UUIDs Primitives carrying the class map
     */
    void applyDefaultLeafClassSpectra(const std::string &class_map_file, size_t class_count, const std::vector<uint> &UUIDs);

    //! Set by changes to the model that make the radiative properties out of date whatever else has changed (see radiativePropertiesAreCurrent())
    bool radiativepropertiesneedupdate = true;

    //! State of the model that the radiative properties were last built from (see radiativePropertyModelState())
    std::string radiative_property_model_state;

    //! Revision of each primitive data label the radiative properties were last built from (see helios::Context::getPrimitiveDataRevision())
    std::map<std::string, uint64_t> radiative_property_data_revisions;

    //! Revision of each object data label the radiative properties were last built from (see helios::Context::getObjectDataRevision())
    std::map<std::string, uint64_t> radiative_property_object_data_revisions;

    //! Whether primitives without optical properties of their own take the default spectra of their parent object (see enableDefaultSurfaceSpectra())
    bool default_surface_spectra_enabled = true;

    //! Version of the global data of each spectrum and palette albedo the radiative properties were last built from (see helios::Context::getGlobalDataVersion())
    std::map<std::string, uint64_t> radiative_property_global_data_versions;

    //! Material revision of the Context when the radiative properties were last built
    uint64_t radiative_property_material_revision = 0;

    //! Spectral texture revision of the Context when the radiative properties were last built
    uint64_t radiative_property_spectral_texture_revision = 0;

    //! Number of times updateRadiativeProperties() has rebuilt the radiative properties from the Context, which the self-tests read to check that runBand() rebuilds them only when needed
    size_t radiative_property_build_count = 0;

    //! Whether camera images interpolate the outgoing flux across each facet rather than holding it constant
    bool cameraflux_smoothing_enabled = false;

    //! Angle between adjacent facet normals above which a mesh edge is treated as a hard crease and flux is not averaged across it
    float cameraflux_smoothing_crease_angle = 30.f;

    //! Whether camera flux smoothing was toggled after the geometry was built while the Context's geometry differed from that build, so that the topology could not be uploaded without
    //! mixing the two; cleared when the geometry is rebuilt (see enableCameraFluxSmoothing() and runBand())
    bool cameraflux_smoothing_topology_stale = false;

    //! Number of distinct shared vertices the smoothing topology refers to
    size_t smoothing_vertex_count = 0;

    //! Shared vertex index for each corner of each primitive, four entries per primitive in GPU buffer order
    /**
     * Entry `4*p` is negative for a primitive taking no part in smoothing, and entry `4*p+3` is negative for a triangle, which has only three corners.
     */
    std::vector<int> smoothing_vertex_indices;

    //! Total facet area meeting at each shared vertex, used to weight the average
    std::vector<float> smoothing_vertex_area;

    //! Area of each primitive, in GPU buffer order, cached so that it is not recomputed for every band
    std::vector<float> smoothing_primitive_area;

    //! Unit shading normal at each shared vertex, three entries per vertex: the mean of the normals of the facets that meet there, each weighted by its angle at the vertex
    /**
     * Used by cameras for the angle-dependent terms of specular surface layers, which a scalar flux cannot carry. The normals of the facets meeting at a vertex are first oriented to agree with one of them, so
     * that oppositely wound facets do not cancel; the camera program orients each vertex normal to the facet it shades. Empty when smoothing is disabled.
     */
    std::vector<float> smoothing_vertex_normals;

    //! Whether the backend currently holds smoothing_vertex_normals, which it needs only while smoothing is enabled and there is a radiation source or some primitive has a specular surface layer
    bool smoothing_vertex_normals_uploaded = false;


    //! Whether the backend currently holds the vertex moments of normal-mapped primitives (see accumulateNormalMapMomentsAtVertices()), which it needs only while smoothing is enabled and there are maps
    bool vertex_normal_map_moments_uploaded = false;

    //! Unit normal of each primitive taking part in smoothing, in GPU buffer order, from its corner positions (zero for the others)
    std::vector<helios::vec3> smoothing_facet_normal;

    //! Centroid of each primitive taking part in smoothing, in GPU buffer order (zero for the others)
    std::vector<helios::vec3> smoothing_facet_centroid;

    //! Build the shared vertex topology that camera flux smoothing accumulates onto
    /**
     * Walks the participating objects once, assigns every shared vertex a slot in one flat buffer, and records which slots each primitive's corners belong to. Called from updateGeometry(), because the
     * topology is only valid for the primitive ordering that build produced.
     */
    void buildCameraFluxSmoothingTopology();

    //! Rebuild the shared vertex topology and re-upload the geometry that carries it
    /**
     * Used when smoothing is toggled after the geometry has already been built, which the ordinary path does not cover because the topology is normally uploaded as part of updateGeometry().
     */
    void uploadCameraFluxSmoothingTopology();

    //! Resample the per-primitive outgoing flux onto the shared vertices
    /**
     * \param[in] flux_top Per-primitive outgoing radiation for the top face, indexed [component][primitive][band].
     * \param[in] flux_bottom Per-primitive outgoing radiation for the bottom face, indexed [component][primitive][band].
     * \param[in] band_count Number of bands in the current launch.
     * \param[in] component_count Number of outgoing components: 2 when some primitive has a specular surface layer, whose reflection is the second, and 1 otherwise.
     * \param[out] vertex_flux_top Area-weighted mean top-face radiation at each shared vertex, indexed [component][vertex][band].
     * \param[out] vertex_flux_bottom Area-weighted mean bottom-face radiation at each shared vertex, indexed [component][vertex][band].
     * \param[in] background_field [optional] True to average the background radiation field (see RayTracingGeometry::periodicDualField()), which leaves out the primitives excluded from the periodic boundary.
     */
    void accumulateCameraFluxAtVertices(const std::vector<float> &flux_top, const std::vector<float> &flux_bottom, size_t band_count, size_t component_count, std::vector<float> &vertex_flux_top, std::vector<float> &vertex_flux_bottom,
                                        bool background_field = false) const;

    //! Remove from a camera's outgoing radiation the part each smoothed primitive reflects and transmits of the sources' direct radiation, before the rest is averaged onto the shared vertices
    /**
     * With camera flux smoothing, the camera evaluates the direct radiation per pixel sample, with the interpolated shading normal and a shadow ray toward each source, instead of interpolating it from the
     * vertices, so the brightness follows the curvature of the surface the tessellation stands for and a shadow edge falls where the geometry puts it. This removes the direct radiation the facet received
     * from the values to be averaged, so that the camera does not count it twice. Each facet's direct radiation from source s, E_s, reached
     * the face toward the source, which reflects rho_cam E_s and passes tau_cam E_s to the other face; a primitive with a surface layer keeps (1 - a(mu)) of it in its body. The face toward a finite source
     * is decided from the facet's centroid.
     * \param[inout] camera_scatter_top Camera-weighted outgoing radiation of the top faces, [component][primitive][band]; the direct part is removed from the first component.
     * \param[inout] camera_scatter_bottom The same for the bottom faces.
     * \param[in] direct_flux Direct radiation reaching each primitive from each source, [source][primitive][launch band] (see RayTracingBackend::getDirectFluxResults()).
     * \param[in] camera_index Position of the camera in the camera-weighted material buffers.
     * \param[in] band_launch_flag Which global bands the current launch covers.
     */
    void subtractCameraDirectFlux(std::vector<float> &camera_scatter_top, std::vector<float> &camera_scatter_bottom, const std::vector<float> &direct_flux, uint camera_index, const std::vector<char> &band_launch_flag) const;

    //! Average the directions of the diffuse radiation reaching the faces of primitives with normal maps onto the shared vertices, for camera flux smoothing
    /**
     * The first moment of the radiation reaching each face of a mapped primitive (see RayTracingGeometry::normal_map_slots) shades its scattered light per texel in camera images. Recorded per primitive
     * from a limited number of rays, it differs a little from one facet to the next, which shows as steps at the facet edges; each vertex therefore averages, by area, the mapped facets meeting there,
     * and the camera interpolates the vertex values across the facet as it does the outgoing radiation. Each facet contributes only the part of its moment along the facet (the part along
     * its normal does not shade the relief, and averaging it across a curved surface would turn it into relief). Facets without a map take no part.
     * \param[in] moments Values per [normal-map slot][face][launch band][3] (see RayTracingBackend::getNormalMapMoments()).
     * \param[in] launch_band_count Number of launched bands.
     * \param[out] vertex_moments Values per [vertex][face][launch band][3].
     * \param[in] background_field [optional] True to average the background radiation field (see RayTracingGeometry::periodicDualField()), which leaves out the primitives excluded from the periodic boundary.
     */
    void accumulateNormalMapMomentsAtVertices(const std::vector<float> &moments, size_t launch_band_count, std::vector<float> &vertex_moments, bool background_field = false) const;

    //! Average the radiation reaching and leaving the faces of primitives with a spectral texture onto the shared vertices, for camera flux smoothing
    /**
     * Only what the camera interpolates is averaged: the radiation reaching each face from the sky and from other surfaces (the last source slot) and the radiation each face emits. The direct radiation
     * of the sources, in the other slots, the camera evaluates per pixel sample (see subtractCameraDirectFlux()), so it is not carried by the vertices. Each vertex takes the area-weighted mean over the
     * primitives with a spectral texture that meet there, so that the zeros recorded for the others do not dilute it.
     * \param[in] spectral_incident Radiation reaching each face, per [face][source slot][primitive][band] (see RayTracingResults::spectral_incident).
     * \param[in] spectral_emitted Radiation emitted by each face, per [face][primitive][band].
     * \param[in] slot_count Number of source slots: the sources and, last, the sky and other surfaces.
     * \param[in] band_count Number of bands in the current launch.
     * \param[out] vertex_values Values per [face][layer][vertex][band], where layer 0 is the last source slot and layer 1 the emitted radiation (see RayTracingBackend::uploadSpectralVertexIncident()).
     * \param[in] background_field [optional] True to average the background radiation field (see RayTracingGeometry::periodicDualField()), which leaves out the primitives excluded from the periodic boundary.
     */
    void accumulateSpectralIncidentAtVertices(const std::vector<float> &spectral_incident, const std::vector<float> &spectral_emitted, size_t slot_count, size_t band_count, std::vector<float> &vertex_values, bool background_field = false) const;

    //! Sum a camera's white reference over the surfaces its pixels see, for its "auto" white balance
    /**
     * Each pixel contributes the white reference of the primitive its centre ray hit, on the face of that primitive that looks towards the camera, so the sum weights the light illuminating the scene by
     * how much of the image it lights. Pixels that see the sky contribute nothing.
     * \param[inout] camera Camera whose pixel_label_UUID holds the labels of the render just completed. Its white_reference_band_totals entry is set for each of its bands in \p band_labels.
     * \param[in] camera_index Position of the camera in the per-camera blocks of the white reference buffers.
     * \param[in] band_labels Bands of the current launch, in the order of the white reference buffers.
     * \param[in] white_reference_top_cam White reference of the top face of every primitive, indexed [camera][primitive][band].
     * \param[in] white_reference_bottom_cam White reference of the bottom face, same layout.
     */
    void sumCameraWhiteReference(RadiationCamera &camera, uint camera_index, const std::vector<std::string> &band_labels, const std::vector<float> &white_reference_top_cam, const std::vector<float> &white_reference_bottom_cam) const;

    std::vector<bool> isbandpropertyinitialized;

    bool islightvisualizationenabled = false;
    bool iscameravisualizationenabled = false;

    //! Names of additional primitive data to add to the Context
    std::vector<std::string> output_prim_data;

    std::vector<std::string> spectral_library_files;

    // Helper methods for Prague Sky Model spectral integration from Context
    float integrateOverResponse(const std::vector<float> &wavelengths, const std::vector<float> &values, const std::vector<helios::vec2> &camera_response) const;

    float weightedAverageOverResponse(const std::vector<float> &wavelengths, const std::vector<float> &param_values, const std::vector<float> &weight_values, const std::vector<helios::vec2> &camera_response) const;

    float computeAngularNormalization(float circ_str, float circ_width, float horiz_bright) const;
};

#endif
