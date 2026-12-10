/**
 * \file "Context_fileIO.cpp" Filesystem input/output functions within the Context.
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

#include "Context.h"

using namespace helios;

// Geometric tolerance for triangle area validation
// Triangles with area below this threshold are considered degenerate and skipped
static constexpr float MIN_TRIANGLE_AREA_THRESHOLD = 1e-8f;

// Crease angle used when generating vertex normals for a mesh whose source file supplied none.
//
// 180 degrees smooths across every edge, which is the only value that leaves the mesh topology untouched.
// A narrower angle splits each vertex whose incident faces straddle it into one copy per smooth group, and
// that splitting unwelds the shared vertices the mesh was loaded with: a cube reloaded from PLY went from 8
// vertices to 24 and stopped reporting as closed, so isPolymeshObjectClosed() turned false and
// getPolymeshObjectVolume() threw for geometry that is genuinely watertight. Generating normals must not
// cost a mesh its topology, since a file that omits normals says nothing about whether its author cared
// about volume queries.
//
// Smoothing everything is also the right default for the meshes this actually affects. Exporters omit
// normals for organic, densely-tessellated surfaces far more often than for hard-surface models: the
// shipped SoybeanPod has a median dihedral angle of 11 degrees with only 3.4% of its edges above 60, so
// there is almost nothing there that should read as a hard edge. A model that genuinely needs hard edges
// generally ships the authored normals that express them, and those are never overwritten; a caller who
// wants a specific crease angle can still call computePolymeshObjectVertexNormals() explicitly, accepting
// the vertex split that implies.
static constexpr float default_import_crease_angle_degrees = 180.f;

int XMLparser::parse_data_float(const pugi::xml_node &node_data, std::vector<float> &data) {
    std::string data_str = node_data.child_value();
    data.resize(0);
    if (!data_str.empty()) {
        std::istringstream data_stream(data_str);
        std::string tmp_s;
        float tmp_f;
        while (data_stream >> tmp_s) {
            if (parse_float(tmp_s, tmp_f)) {
                data.push_back(tmp_f);
            } else {
                return 2;
            }
        }
    } else {
        return 1;
    }

    return 0;
}

int XMLparser::parse_data_double(const pugi::xml_node &node_data, std::vector<double> &data) {
    std::string data_str = node_data.child_value();
    data.resize(0);
    if (!data_str.empty()) {
        std::istringstream data_stream(data_str);
        std::string tmp_s;
        double tmp_f;
        while (data_stream >> tmp_s) {
            if (parse_double(tmp_s, tmp_f)) {
                data.push_back(tmp_f);
            } else {
                return 2;
            }
        }
    } else {
        return 1;
    }

    return 0;
}

int XMLparser::parse_data_int(const pugi::xml_node &node_data, std::vector<int> &data) {
    std::string data_str = node_data.child_value();
    data.resize(0);
    if (!data_str.empty()) {
        std::istringstream data_stream(data_str);
        std::string tmp_s;
        int tmp_f;
        while (data_stream >> tmp_s) {
            if (parse_int(tmp_s, tmp_f)) {
                data.push_back(tmp_f);
            } else {
                return 2;
            }
        }
    } else {
        return 1;
    }

    return 0;
}

int XMLparser::parse_data_uint(const pugi::xml_node &node_data, std::vector<uint> &data) {
    std::string data_str = node_data.child_value();
    data.resize(0);
    if (!data_str.empty()) {
        std::istringstream data_stream(data_str);
        std::string tmp_s;
        uint tmp_f;
        while (data_stream >> tmp_s) {
            if (parse_uint(tmp_s, tmp_f)) {
                data.push_back(tmp_f);
            } else {
                return 2;
            }
        }
    } else {
        return 1;
    }

    return 0;
}

int XMLparser::parse_data_string(const pugi::xml_node &node_data, std::vector<std::string> &data) {
    // Text that starts with a double quote is a list of quoted values separated by whitespace, in which a backslash escapes a double quote or
    // another backslash; Context::writeXML() writes it this way. Unquoted text is a list of values separated by whitespace, which is how Helios
    // 1.3.97 and earlier wrote string data, so a value containing a space must be quoted.
    const std::string data_str = trim_whitespace(node_data.child_value());
    data.resize(0);
    if (data_str.empty()) {
        return 1;
    }

    if (data_str.front() != '"') {
        std::istringstream data_stream(data_str);
        std::string value;
        while (data_stream >> value) {
            data.push_back(value);
        }
        return 0;
    }

    size_t position = 0;
    while (position < data_str.size()) {
        if (std::isspace(static_cast<unsigned char>(data_str[position]))) {
            position++;
            continue;
        }
        if (data_str[position] != '"') {
            data.resize(0);
            return 2; // text outside of quotes
        }
        position++;
        std::string value;
        bool closed = false;
        while (position < data_str.size()) {
            const char c = data_str[position++];
            if (c == '\\' && position < data_str.size()) {
                value += data_str[position++];
            } else if (c == '"') {
                closed = true;
                break;
            } else {
                value += c;
            }
        }
        if (!closed) {
            data.resize(0);
            return 2; // a quoted value that is never closed
        }
        data.push_back(value);
    }

    return 0;
}

int XMLparser::parse_data_vec2(const pugi::xml_node &node_data, std::vector<vec2> &data) {
    std::string data_str = node_data.child_value();
    data.resize(0);
    if (!data_str.empty()) {
        std::istringstream data_stream(data_str);
        std::vector<std::string> tmp_s(2);
        vec2 tmp;
        while (data_stream >> tmp_s[0]) {
            data_stream >> tmp_s[1];
            if (!parse_float(tmp_s[0], tmp.x) || !parse_float(tmp_s[1], tmp.y)) {
                return 2;
            } else {
                data.push_back(tmp);
            }
        }
    } else {
        return 1;
    }

    return 0;
}

int XMLparser::parse_data_vec3(const pugi::xml_node &node_data, std::vector<vec3> &data) {
    std::string data_str = node_data.child_value();
    data.resize(0);
    if (!data_str.empty()) {
        std::istringstream data_stream(data_str);
        std::vector<std::string> tmp_s(3);
        vec3 tmp;
        while (data_stream >> tmp_s[0]) {
            data_stream >> tmp_s[1];
            data_stream >> tmp_s[2];
            if (!parse_float(tmp_s[0], tmp.x) || !parse_float(tmp_s[1], tmp.y) || !parse_float(tmp_s[2], tmp.z)) {
                return 2;
            } else {
                data.push_back(tmp);
            }
        }
    } else {
        return 1;
    }

    return 0;
}

int XMLparser::parse_data_vec4(const pugi::xml_node &node_data, std::vector<vec4> &data) {
    std::string data_str = node_data.child_value();
    data.resize(0);
    if (!data_str.empty()) {
        std::istringstream data_stream(data_str);
        std::vector<std::string> tmp_s(4);
        vec4 tmp;
        while (data_stream >> tmp_s[0]) {
            data_stream >> tmp_s[1];
            data_stream >> tmp_s[2];
            data_stream >> tmp_s[3];
            if (!parse_float(tmp_s[0], tmp.x) || !parse_float(tmp_s[1], tmp.y) || !parse_float(tmp_s[2], tmp.z) || !parse_float(tmp_s[3], tmp.w)) {
                return 2;
            } else {
                data.push_back(tmp);
            }
        }
    } else {
        return 1;
    }

    return 0;
}

int XMLparser::parse_data_int2(const pugi::xml_node &node_data, std::vector<int2> &data) {
    std::string data_str = node_data.child_value();
    data.resize(0);
    if (!data_str.empty()) {
        std::istringstream data_stream(data_str);
        std::vector<std::string> tmp_s(2);
        int2 tmp;
        while (data_stream >> tmp_s[0]) {
            data_stream >> tmp_s[1];
            if (!parse_int(tmp_s[0], tmp.x) || !parse_int(tmp_s[1], tmp.y)) {
                return 2;
            } else {
                data.push_back(tmp);
            }
        }
    } else {
        return 1;
    }

    return 0;
}

int XMLparser::parse_data_int3(const pugi::xml_node &node_data, std::vector<int3> &data) {
    std::string data_str = node_data.child_value();
    data.resize(0);
    if (!data_str.empty()) {
        std::istringstream data_stream(data_str);
        std::vector<std::string> tmp_s(3);
        int3 tmp;
        while (data_stream >> tmp_s[0]) {
            data_stream >> tmp_s[1];
            data_stream >> tmp_s[2];
            if (!parse_int(tmp_s[0], tmp.x) || !parse_int(tmp_s[1], tmp.y) || !parse_int(tmp_s[2], tmp.z)) {
                return 2;
            } else {
                data.push_back(tmp);
            }
        }
    } else {
        return 1;
    }

    return 0;
}

int XMLparser::parse_data_int4(const pugi::xml_node &node_data, std::vector<int4> &data) {
    std::string data_str = node_data.child_value();
    data.resize(0);
    if (!data_str.empty()) {
        std::istringstream data_stream(data_str);
        std::vector<std::string> tmp_s(4);
        int4 tmp;
        while (data_stream >> tmp_s[0]) {
            data_stream >> tmp_s[1];
            data_stream >> tmp_s[2];
            data_stream >> tmp_s[3];
            if (!parse_int(tmp_s[0], tmp.x) || !parse_int(tmp_s[1], tmp.y) || !parse_int(tmp_s[2], tmp.z) || !parse_int(tmp_s[3], tmp.w)) {
                return 2;
            } else {
                data.push_back(tmp);
            }
        }
    } else {
        return 1;
    }

    return 0;
}

int XMLparser::parse_objID(const pugi::xml_node &node, uint &objID) {
    pugi::xml_node objID_node = node.child("objID");
    std::string oid = trim_whitespace(objID_node.child_value());
    objID = 0;
    if (!oid.empty()) {
        if (!parse_uint(oid, objID)) {
            return 2;
        }
    } else {
        return 1;
    }

    return 0;
}

int XMLparser::parse_transform(const pugi::xml_node &node, float (&transform)[16]) {
    pugi::xml_node transform_node = node.child("transform");

    std::string transform_str = transform_node.child_value();
    if (transform_str.empty()) {
        makeIdentityMatrix(transform);
        return 1;
    } else {
        std::istringstream stream(transform_str);
        std::string tmp_s;
        float tmp;
        int i = 0;
        while (stream >> tmp_s) {
            if (!parse_float(tmp_s, tmp)) {
                return 2;
            }
            if (i >= 16) {
                // More than 16 values: stop before writing past the end of the caller's array.
                return 3;
            }
            transform[i] = tmp;
            i++;
        }
        if (i != 16) {
            return 3;
        }
    }
    return 0;
}

int XMLparser::parse_texture(const pugi::xml_node &node, std::string &texture) {
    pugi::xml_node texture_node = node.child("texture");
    std::string texfile = trim_whitespace(texture_node.child_value());
    if (texfile.empty()) {
        texture = "none";
        return 1;
    } else {
        texture = texfile;
        return 0;
    }
}

int XMLparser::parse_textureUV(const pugi::xml_node &node, std::vector<vec2> &uvs) {
    pugi::xml_node uv_node = node.child("textureUV");
    std::string texUV = uv_node.child_value();
    if (!texUV.empty()) {
        std::istringstream uv_stream(texUV);
        std::vector<std::string> tmp_s(2);
        vec2 tmp;
        while (uv_stream >> tmp_s[0]) {
            uv_stream >> tmp_s[1];
            if (!parse_float(tmp_s[0], tmp.x) || !parse_float(tmp_s[1], tmp.y)) {
                return 2;
            } else {
                uvs.push_back(tmp);
            }
        }
    } else {
        return 1;
    }

    return 0;
}

int XMLparser::parse_solid_fraction(const pugi::xml_node &node, float &solid_fraction) {
    pugi::xml_node sfrac_node = node.child("solid_fraction");
    std::string sfrac = trim_whitespace(sfrac_node.child_value());
    if (!sfrac.empty()) {
        if (!parse_float(sfrac, solid_fraction)) {
            return 2;
        }
    } else {
        return 1;
    }
    return 0;
}

int XMLparser::parse_vertices(const pugi::xml_node &node, std::vector<float> &vertices) {
    vertices.resize(12);

    pugi::xml_node vertices_node = node.child("vertices");

    std::string vertices_str = vertices_node.child_value();
    if (!vertices_str.empty()) {
        std::istringstream stream(vertices_str);
        std::string tmp_s;
        float tmp;
        int i = 0;
        while (stream >> tmp_s) {
            if (i > 11) {
                return 3;
            } else if (parse_float(tmp_s, tmp)) {
                vertices.at(i) = tmp;
                i++;
            } else {
                return 2;
            }
        }
        vertices.resize(i);
    } else {
        return 1;
    }

    return 0;
}

int XMLparser::parse_subdivisions(const pugi::xml_node &node, uint &subdivisions) {
    pugi::xml_node subdiv_node = node.child("subdivisions");
    std::string subdiv = trim_whitespace(subdiv_node.child_value());
    if (!subdiv.empty()) {
        if (!parse_uint(subdiv, subdivisions)) {
            return 2;
        }
    } else {
        return 1;
    }
    return 0;
}

int XMLparser::parse_subdivisions(const pugi::xml_node &node, int2 &subdivisions) {
    pugi::xml_node subdiv_node = node.child("subdivisions");
    std::string subdiv = trim_whitespace(subdiv_node.child_value());
    if (!subdiv.empty()) {
        std::istringstream data_stream(subdiv);
        std::vector<std::string> tmp_s(2);
        data_stream >> tmp_s[0];
        data_stream >> tmp_s[1];
        if (!parse_int(tmp_s[0], subdivisions.x) || !parse_int(tmp_s[1], subdivisions.y)) {
            return 2;
        }
    } else {
        return 1;
    }
    return 0;
}

int XMLparser::parse_subdivisions(const pugi::xml_node &node, int3 &subdivisions) {
    pugi::xml_node subdiv_node = node.child("subdivisions");
    std::string subdiv = trim_whitespace(subdiv_node.child_value());
    if (!subdiv.empty()) {
        std::istringstream data_stream(subdiv);
        std::vector<std::string> tmp_s(3);
        data_stream >> tmp_s[0];
        data_stream >> tmp_s[1];
        data_stream >> tmp_s[2];
        if (!parse_int(tmp_s[0], subdivisions.x) || !parse_int(tmp_s[1], subdivisions.y) || !parse_int(tmp_s[2], subdivisions.z)) {
            return 2;
        }
    } else {
        return 1;
    }
    return 0;
}

int XMLparser::parse_texture_repeat(const pugi::xml_node &node, int2 &texture_repeat) {
    pugi::xml_node repeat_node = node.child("texture_repeat");
    std::string repeat = trim_whitespace(repeat_node.child_value());
    if (!repeat.empty()) {
        std::istringstream data_stream(repeat);
        std::vector<std::string> tmp_s(2);
        data_stream >> tmp_s[0];
        data_stream >> tmp_s[1];
        if (!parse_int(tmp_s[0], texture_repeat.x) || !parse_int(tmp_s[1], texture_repeat.y)) {
            return 2;
        }
    } else {
        return 1;
    }
    return 0;
}

int XMLparser::parse_adaptive_refinement(const pugi::xml_node &node, AdaptiveTileRefinement &refinement) {
    pugi::xml_node refinement_node = node.child("adaptive_refinement");
    std::string refinement_str = trim_whitespace(refinement_node.child_value());
    if (refinement_str.empty()) {
        return 1;
    }

    std::istringstream data_stream(refinement_str);
    std::vector<float> values;
    std::string tmp_s;
    while (data_stream >> tmp_s) {
        float value;
        if (!parse_float(tmp_s, value)) {
            return 2;
        }
        values.push_back(value);
    }

    if (values.size() < 5) {
        return 3;
    }

    refinement.target = make_vec2(values.at(0), values.at(1));
    refinement.subpatch_size_min = values.at(2);
    refinement.subpatch_size_max = values.at(3);
    refinement.transition_exponent = values.at(4);

    return 0;
}

int XMLparser::parse_nodes(const pugi::xml_node &node, std::vector<vec3> &nodes) {
    pugi::xml_node node_data = node.child("nodes");
    std::string data_str = node_data.child_value();
    nodes.resize(0);
    if (!data_str.empty()) {
        std::istringstream data_stream(data_str);
        std::vector<std::string> tmp_s(3);
        vec3 tmp;
        while (data_stream >> tmp_s[0]) {
            data_stream >> tmp_s[1];
            data_stream >> tmp_s[2];
            if (!parse_float(tmp_s[0], tmp.x) || !parse_float(tmp_s[1], tmp.y) || !parse_float(tmp_s[2], tmp.z)) {
                return 2;
            } else {
                nodes.push_back(tmp);
            }
        }
    } else {
        return 1;
    }

    return 0;
}

int XMLparser::parse_radius(const pugi::xml_node &node, std::vector<float> &radius) {
    pugi::xml_node node_data = node.child("radius");
    std::string data_str = node_data.child_value();
    radius.resize(0);
    if (!data_str.empty()) {
        std::istringstream data_stream(data_str);
        std::string tmp_s;
        float tmp_f;
        while (data_stream >> tmp_s) {
            if (parse_float(tmp_s, tmp_f)) {
                radius.push_back(tmp_f);
            } else {
                return 2;
            }
        }
    } else {
        return 1;
    }

    return 0;
}

void Context::loadMaterialData(pugi::xml_node mat_node, const std::string &material_label) {
    // Load uint data
    for (pugi::xml_node data = mat_node.child("data_uint"); data; data = data.next_sibling("data_uint")) {
        const char *label = data.attribute("label").value();
        std::vector<uint> datav;
        if (XMLparser::parse_data_uint(data, datav) != 0 || datav.empty()) {
            helios_runtime_error("ERROR (Context::loadXML): Material data tag <data_uint> with label " + std::string(label) + " contained invalid data.");
        }
        if (datav.size() == 1) {
            setMaterialData(material_label, label, datav.front());
        } else if (datav.size() > 1) {
            setMaterialData(material_label, label, datav);
        }
    }

    // Load int data
    for (pugi::xml_node data = mat_node.child("data_int"); data; data = data.next_sibling("data_int")) {
        const char *label = data.attribute("label").value();
        std::vector<int> datav;
        if (XMLparser::parse_data_int(data, datav) != 0 || datav.empty()) {
            helios_runtime_error("ERROR (Context::loadXML): Material data tag <data_int> with label " + std::string(label) + " contained invalid data.");
        }
        if (datav.size() == 1) {
            setMaterialData(material_label, label, datav.front());
        } else if (datav.size() > 1) {
            setMaterialData(material_label, label, datav);
        }
    }

    // Load float data
    for (pugi::xml_node data = mat_node.child("data_float"); data; data = data.next_sibling("data_float")) {
        const char *label = data.attribute("label").value();
        std::vector<float> datav;
        if (XMLparser::parse_data_float(data, datav) != 0 || datav.empty()) {
            helios_runtime_error("ERROR (Context::loadXML): Material data tag <data_float> with label " + std::string(label) + " contained invalid data.");
        }
        if (datav.size() == 1) {
            setMaterialData(material_label, label, datav.front());
        } else if (datav.size() > 1) {
            setMaterialData(material_label, label, datav);
        }
    }

    // Load double data
    for (pugi::xml_node data = mat_node.child("data_double"); data; data = data.next_sibling("data_double")) {
        const char *label = data.attribute("label").value();
        std::vector<double> datav;
        if (XMLparser::parse_data_double(data, datav) != 0 || datav.empty()) {
            helios_runtime_error("ERROR (Context::loadXML): Material data tag <data_double> with label " + std::string(label) + " contained invalid data.");
        }
        if (datav.size() == 1) {
            setMaterialData(material_label, label, datav.front());
        } else if (datav.size() > 1) {
            setMaterialData(material_label, label, datav);
        }
    }

    // Load vec2 data
    for (pugi::xml_node data = mat_node.child("data_vec2"); data; data = data.next_sibling("data_vec2")) {
        const char *label = data.attribute("label").value();
        std::vector<vec2> datav;
        if (XMLparser::parse_data_vec2(data, datav) != 0 || datav.empty()) {
            helios_runtime_error("ERROR (Context::loadXML): Material data tag <data_vec2> with label " + std::string(label) + " contained invalid data.");
        }
        if (datav.size() == 1) {
            setMaterialData(material_label, label, datav.front());
        } else if (datav.size() > 1) {
            setMaterialData(material_label, label, datav);
        }
    }

    // Load vec3 data
    for (pugi::xml_node data = mat_node.child("data_vec3"); data; data = data.next_sibling("data_vec3")) {
        const char *label = data.attribute("label").value();
        std::vector<vec3> datav;
        if (XMLparser::parse_data_vec3(data, datav) != 0 || datav.empty()) {
            helios_runtime_error("ERROR (Context::loadXML): Material data tag <data_vec3> with label " + std::string(label) + " contained invalid data.");
        }
        if (datav.size() == 1) {
            setMaterialData(material_label, label, datav.front());
        } else if (datav.size() > 1) {
            setMaterialData(material_label, label, datav);
        }
    }

    // Load vec4 data
    for (pugi::xml_node data = mat_node.child("data_vec4"); data; data = data.next_sibling("data_vec4")) {
        const char *label = data.attribute("label").value();
        std::vector<vec4> datav;
        if (XMLparser::parse_data_vec4(data, datav) != 0 || datav.empty()) {
            helios_runtime_error("ERROR (Context::loadXML): Material data tag <data_vec4> with label " + std::string(label) + " contained invalid data.");
        }
        if (datav.size() == 1) {
            setMaterialData(material_label, label, datav.front());
        } else if (datav.size() > 1) {
            setMaterialData(material_label, label, datav);
        }
    }

    // Load int2 data
    for (pugi::xml_node data = mat_node.child("data_int2"); data; data = data.next_sibling("data_int2")) {
        const char *label = data.attribute("label").value();
        std::vector<int2> datav;
        if (XMLparser::parse_data_int2(data, datav) != 0 || datav.empty()) {
            helios_runtime_error("ERROR (Context::loadXML): Material data tag <data_int2> with label " + std::string(label) + " contained invalid data.");
        }
        if (datav.size() == 1) {
            setMaterialData(material_label, label, datav.front());
        } else if (datav.size() > 1) {
            setMaterialData(material_label, label, datav);
        }
    }

    // Load int3 data
    for (pugi::xml_node data = mat_node.child("data_int3"); data; data = data.next_sibling("data_int3")) {
        const char *label = data.attribute("label").value();
        std::vector<int3> datav;
        if (XMLparser::parse_data_int3(data, datav) != 0 || datav.empty()) {
            helios_runtime_error("ERROR (Context::loadXML): Material data tag <data_int3> with label " + std::string(label) + " contained invalid data.");
        }
        if (datav.size() == 1) {
            setMaterialData(material_label, label, datav.front());
        } else if (datav.size() > 1) {
            setMaterialData(material_label, label, datav);
        }
    }

    // Load int4 data
    for (pugi::xml_node data = mat_node.child("data_int4"); data; data = data.next_sibling("data_int4")) {
        const char *label = data.attribute("label").value();
        std::vector<int4> datav;
        if (XMLparser::parse_data_int4(data, datav) != 0 || datav.empty()) {
            helios_runtime_error("ERROR (Context::loadXML): Material data tag <data_int4> with label " + std::string(label) + " contained invalid data.");
        }
        if (datav.size() == 1) {
            setMaterialData(material_label, label, datav.front());
        } else if (datav.size() > 1) {
            setMaterialData(material_label, label, datav);
        }
    }

    // Load string data
    for (pugi::xml_node data = mat_node.child("data_string"); data; data = data.next_sibling("data_string")) {
        const char *label = data.attribute("label").value();
        std::vector<std::string> datav;
        if (XMLparser::parse_data_string(data, datav) != 0 || datav.empty()) {
            helios_runtime_error("ERROR (Context::loadXML): Material data tag <data_string> with label " + std::string(label) + " contained invalid data.");
        }
        if (datav.size() == 1) {
            setMaterialData(material_label, label, datav.front());
        } else if (datav.size() > 1) {
            setMaterialData(material_label, label, datav);
        }
    }
}

void Context::loadPData(pugi::xml_node p, uint UUID) {
    for (pugi::xml_node data = p.child("data_int"); data; data = data.next_sibling("data_int")) {
        const char *label = data.attribute("label").value();

        std::vector<int> datav;
        if (XMLparser::parse_data_int(data, datav) != 0 || datav.empty()) {
            helios_runtime_error("ERROR (Context::loadXML): Primitive data tag <data_int> with label " + std::string(label) + " contained invalid data.");
        }

        if (datav.size() == 1) {
            setPrimitiveData(UUID, label, datav.front());
        } else if (datav.size() > 1) {
            setPrimitiveData(UUID, label, datav);
        }
    }

    for (pugi::xml_node data = p.child("data_uint"); data; data = data.next_sibling("data_uint")) {
        const char *label = data.attribute("label").value();

        std::vector<uint> datav;
        if (XMLparser::parse_data_uint(data, datav) != 0 || datav.empty()) {
            helios_runtime_error("ERROR (Context::loadXML): Primitive data tag <data_uint> with label " + std::string(label) + " contained invalid data.");
        }

        if (datav.size() == 1) {
            setPrimitiveData(UUID, label, datav.front());
        } else if (datav.size() > 1) {
            setPrimitiveData(UUID, label, datav);
        }
    }

    for (pugi::xml_node data = p.child("data_float"); data; data = data.next_sibling("data_float")) {
        const char *label = data.attribute("label").value();

        std::vector<float> datav;
        if (XMLparser::parse_data_float(data, datav) != 0 || datav.empty()) {
            helios_runtime_error("ERROR (Context::loadXML): Primitive data tag <data_float> with label " + std::string(label) + " contained invalid data.");
        }

        if (datav.size() == 1) {
            setPrimitiveData(UUID, label, datav.front());
        } else if (datav.size() > 1) {
            setPrimitiveData(UUID, label, datav);
        }
    }

    for (pugi::xml_node data = p.child("data_double"); data; data = data.next_sibling("data_double")) {
        const char *label = data.attribute("label").value();

        std::vector<double> datav;
        if (XMLparser::parse_data_double(data, datav) != 0 || datav.empty()) {
            helios_runtime_error("ERROR (Context::loadXML): Primitive data tag <data_double> with label " + std::string(label) + " contained invalid data.");
        }

        if (datav.size() == 1) {
            setPrimitiveData(UUID, label, datav.front());
        } else if (datav.size() > 1) {
            setPrimitiveData(UUID, label, datav);
        }
    }

    for (pugi::xml_node data = p.child("data_vec2"); data; data = data.next_sibling("data_vec2")) {
        const char *label = data.attribute("label").value();

        std::vector<vec2> datav;
        if (XMLparser::parse_data_vec2(data, datav) != 0 || datav.empty()) {
            helios_runtime_error("ERROR (Context::loadXML): Primitive data tag <data_vec2> with label " + std::string(label) + " contained invalid data.");
        }

        if (datav.size() == 1) {
            setPrimitiveData(UUID, label, datav.front());
        } else if (datav.size() > 1) {
            setPrimitiveData(UUID, label, datav);
        }
    }

    for (pugi::xml_node data = p.child("data_vec3"); data; data = data.next_sibling("data_vec3")) {
        const char *label = data.attribute("label").value();

        std::vector<vec3> datav;
        if (XMLparser::parse_data_vec3(data, datav) != 0 || datav.empty()) {
            helios_runtime_error("ERROR (Context::loadXML): Primitive data tag <data_vec3> with label " + std::string(label) + " contained invalid data.");
        }

        if (datav.size() == 1) {
            setPrimitiveData(UUID, label, datav.front());
        } else if (datav.size() > 1) {
            setPrimitiveData(UUID, label, datav);
        }
    }

    for (pugi::xml_node data = p.child("data_vec4"); data; data = data.next_sibling("data_vec4")) {
        const char *label = data.attribute("label").value();

        std::vector<vec4> datav;
        if (XMLparser::parse_data_vec4(data, datav) != 0 || datav.empty()) {
            helios_runtime_error("ERROR (Context::loadXML): Primitive data tag <data_vec4> with label " + std::string(label) + " contained invalid data.");
        }

        if (datav.size() == 1) {
            setPrimitiveData(UUID, label, datav.front());
        } else if (datav.size() > 1) {
            setPrimitiveData(UUID, label, datav);
        }
    }

    for (pugi::xml_node data = p.child("data_int2"); data; data = data.next_sibling("data_int2")) {
        const char *label = data.attribute("label").value();

        std::vector<int2> datav;
        if (XMLparser::parse_data_int2(data, datav) != 0 || datav.empty()) {
            helios_runtime_error("ERROR (Context::loadXML): Primitive data tag <data_int2> with label " + std::string(label) + " contained invalid data.");
        }

        if (datav.size() == 1) {
            setPrimitiveData(UUID, label, datav.front());
        } else if (datav.size() > 1) {
            setPrimitiveData(UUID, label, datav);
        }
    }

    for (pugi::xml_node data = p.child("data_int3"); data; data = data.next_sibling("data_int3")) {
        const char *label = data.attribute("label").value();

        std::vector<int3> datav;
        if (XMLparser::parse_data_int3(data, datav) != 0 || datav.empty()) {
            helios_runtime_error("ERROR (Context::loadXML): Primitive data tag <data_int3> with label " + std::string(label) + " contained invalid data.");
        }

        if (datav.size() == 1) {
            setPrimitiveData(UUID, label, datav.front());
        } else if (datav.size() > 1) {
            setPrimitiveData(UUID, label, datav);
        }
    }

    for (pugi::xml_node data = p.child("data_int4"); data; data = data.next_sibling("data_int4")) {
        const char *label = data.attribute("label").value();

        std::vector<int4> datav;
        if (XMLparser::parse_data_int4(data, datav) != 0 || datav.empty()) {
            helios_runtime_error("ERROR (Context::loadXML): Primitive data tag <data_int4> with label " + std::string(label) + " contained invalid data.");
        }

        if (datav.size() == 1) {
            setPrimitiveData(UUID, label, datav.front());
        } else if (datav.size() > 1) {
            setPrimitiveData(UUID, label, datav);
        }
    }

    for (pugi::xml_node data = p.child("data_string"); data; data = data.next_sibling("data_string")) {
        const char *label = data.attribute("label").value();

        std::vector<std::string> datav;
        if (XMLparser::parse_data_string(data, datav) != 0 || datav.empty()) {
            helios_runtime_error("ERROR (Context::loadXML): Primitive data tag <data_string> with label " + std::string(label) + " contained invalid data.");
        }

        if (datav.size() == 1) {
            setPrimitiveData(UUID, label, datav.front());
        } else if (datav.size() > 1) {
            setPrimitiveData(UUID, label, datav);
        }
    }
}

void Context::loadOData(pugi::xml_node p, uint ID) {
    assert(doesObjectExist(ID));

    for (pugi::xml_node data = p.child("data_int"); data; data = data.next_sibling("data_int")) {
        const char *label = data.attribute("label").value();

        std::vector<int> datav;
        if (XMLparser::parse_data_int(data, datav) != 0 || datav.empty()) {
            helios_runtime_error("ERROR (Context::loadXML): Object data tag <data_int> with label " + std::string(label) + " contained invalid data.");
        }

        if (datav.size() == 1) {
            setObjectData(ID, label, datav.front());
        } else if (datav.size() > 1) {
            setObjectData(ID, label, datav);
        }
    }

    for (pugi::xml_node data = p.child("data_uint"); data; data = data.next_sibling("data_uint")) {
        const char *label = data.attribute("label").value();

        std::vector<uint> datav;
        if (XMLparser::parse_data_uint(data, datav) != 0 || datav.empty()) {
            helios_runtime_error("ERROR (Context::loadXML): Object data tag <data_uint> with label " + std::string(label) + " contained invalid data.");
        }

        if (datav.size() == 1) {
            setObjectData(ID, label, datav.front());
        } else if (datav.size() > 1) {
            setObjectData(ID, label, datav);
        }
    }

    for (pugi::xml_node data = p.child("data_float"); data; data = data.next_sibling("data_float")) {
        const char *label = data.attribute("label").value();

        std::vector<float> datav;
        if (XMLparser::parse_data_float(data, datav) != 0 || datav.empty()) {
            helios_runtime_error("ERROR (Context::loadXML): Object data tag <data_float> with label " + std::string(label) + " contained invalid data.");
        }

        if (datav.size() == 1) {
            setObjectData(ID, label, datav.front());
        } else if (datav.size() > 1) {
            setObjectData(ID, label, datav);
        }
    }

    for (pugi::xml_node data = p.child("data_double"); data; data = data.next_sibling("data_double")) {
        const char *label = data.attribute("label").value();

        std::vector<double> datav;
        if (XMLparser::parse_data_double(data, datav) != 0 || datav.empty()) {
            helios_runtime_error("ERROR (Context::loadXML): Object data tag <data_double> with label " + std::string(label) + " contained invalid data.");
        }

        if (datav.size() == 1) {
            setObjectData(ID, label, datav.front());
        } else if (datav.size() > 1) {
            setObjectData(ID, label, datav);
        }
    }

    for (pugi::xml_node data = p.child("data_vec2"); data; data = data.next_sibling("data_vec2")) {
        const char *label = data.attribute("label").value();

        std::vector<vec2> datav;
        if (XMLparser::parse_data_vec2(data, datav) != 0 || datav.empty()) {
            helios_runtime_error("ERROR (Context::loadXML): Object data tag <data_vec2> with label " + std::string(label) + " contained invalid data.");
        }

        if (datav.size() == 1) {
            setObjectData(ID, label, datav.front());
        } else if (datav.size() > 1) {
            setObjectData(ID, label, datav);
        }
    }

    for (pugi::xml_node data = p.child("data_vec3"); data; data = data.next_sibling("data_vec3")) {
        const char *label = data.attribute("label").value();

        std::vector<vec3> datav;
        if (XMLparser::parse_data_vec3(data, datav) != 0 || datav.empty()) {
            helios_runtime_error("ERROR (Context::loadXML): Object data tag <data_vec3> with label " + std::string(label) + " contained invalid data.");
        }

        if (datav.size() == 1) {
            setObjectData(ID, label, datav.front());
        } else if (datav.size() > 1) {
            setObjectData(ID, label, datav);
        }
    }

    for (pugi::xml_node data = p.child("data_vec4"); data; data = data.next_sibling("data_vec4")) {
        const char *label = data.attribute("label").value();

        std::vector<vec4> datav;
        if (XMLparser::parse_data_vec4(data, datav) != 0 || datav.empty()) {
            helios_runtime_error("ERROR (Context::loadXML): Object data tag <data_vec4> with label " + std::string(label) + " contained invalid data.");
        }

        if (datav.size() == 1) {
            setObjectData(ID, label, datav.front());
        } else if (datav.size() > 1) {
            setObjectData(ID, label, datav);
        }
    }

    for (pugi::xml_node data = p.child("data_int2"); data; data = data.next_sibling("data_int2")) {
        const char *label = data.attribute("label").value();

        std::vector<int2> datav;
        if (XMLparser::parse_data_int2(data, datav) != 0 || datav.empty()) {
            helios_runtime_error("ERROR (Context::loadXML): Object data tag <data_int2> with label " + std::string(label) + " contained invalid data.");
        }

        if (datav.size() == 1) {
            setObjectData(ID, label, datav.front());
        } else if (datav.size() > 1) {
            setObjectData(ID, label, datav);
        }
    }

    for (pugi::xml_node data = p.child("data_int3"); data; data = data.next_sibling("data_int3")) {
        const char *label = data.attribute("label").value();

        std::vector<int3> datav;
        if (XMLparser::parse_data_int3(data, datav) != 0 || datav.empty()) {
            helios_runtime_error("ERROR (Context::loadXML): Object data tag <data_int3> with label " + std::string(label) + " contained invalid data.");
        }

        if (datav.size() == 1) {
            setObjectData(ID, label, datav.front());
        } else if (datav.size() > 1) {
            setObjectData(ID, label, datav);
        }
    }

    for (pugi::xml_node data = p.child("data_int4"); data; data = data.next_sibling("data_int4")) {
        const char *label = data.attribute("label").value();

        std::vector<int4> datav;
        if (XMLparser::parse_data_int4(data, datav) != 0 || datav.empty()) {
            helios_runtime_error("ERROR (Context::loadXML): Object data tag <data_int4> with label " + std::string(label) + " contained invalid data.");
        }

        if (datav.size() == 1) {
            setObjectData(ID, label, datav.front());
        } else if (datav.size() > 1) {
            setObjectData(ID, label, datav);
        }
    }

    for (pugi::xml_node data = p.child("data_string"); data; data = data.next_sibling("data_string")) {
        const char *label = data.attribute("label").value();

        std::vector<std::string> datav;
        if (XMLparser::parse_data_string(data, datav) != 0 || datav.empty()) {
            helios_runtime_error("ERROR (Context::loadXML): Object data tag <data_string> with label " + std::string(label) + " contained invalid data.");
        }

        if (datav.size() == 1) {
            setObjectData(ID, label, datav.front());
        } else if (datav.size() > 1) {
            setObjectData(ID, label, datav);
        }
    }
}

void Context::loadOsubPData(pugi::xml_node p, uint ID, helios::WarningAggregator &warnings) {
    assert(doesObjectExist(ID));

    std::vector<uint> prim_UUIDs = getObjectPointer_private(ID)->getPrimitiveUUIDs();

    int u;

    // writeXML() records each datum's position within the object's sub-primitive list in the <data> label attribute, and omits sub-primitives that do not carry the label, so the data is sparse. Honor that
    // index rather than assuming the entries arrive one per sub-primitive in file order, which silently shifts sparse data onto the wrong primitives. Files written before the index was emitted carry no
    // label attribute; their entries are dense and positional, so the sequential position is used for those.
    auto resolveSubPrimitiveIndex = [&](pugi::xml_node data, int sequential_index, const char *label, uint &resolved_index) -> bool {
        const char *index_str = data.attribute("label").value();
        if (strlen(index_str) > 0) {
            if (!parse_uint(trim_whitespace(index_str), resolved_index)) {
                helios_runtime_error("ERROR (Context::loadXML): Object member primitive data \"" + std::string(label) + "\" has a <data> element whose label attribute of \"" + std::string(index_str) + "\" is not a valid sub-primitive index.");
            }
        } else {
            resolved_index = static_cast<uint>(sequential_index);
        }
        if (resolved_index >= prim_UUIDs.size()) {
            warnings.addWarning("osubpdata_length_mismatch",
                                "There was a problem with reading object primitive data \"" + std::string(label) + "\". The data refers to a sub-primitive that this object does not contain. Skipping remaining data values.");
            return false;
        }
        return true;
    };

    for (pugi::xml_node prim_data = p.child("primitive_data_int"); prim_data; prim_data = prim_data.next_sibling("primitive_data_int")) {
        const char *label = prim_data.attribute("label").value();

        u = 0;
        for (pugi::xml_node data = prim_data.child("data"); data; data = data.next_sibling("data")) {
            uint p_index;
            if (!resolveSubPrimitiveIndex(data, u, label, p_index)) {
                break;
            }

            std::vector<int> datav;
            if (XMLparser::parse_data_int(data, datav) != 0 || datav.empty()) {
                helios_runtime_error("ERROR (Context::loadXML): Object member primitive data tag <primitive_data_int> with label " + std::string(label) + " contained invalid data.");
            }

            if (doesPrimitiveExist(prim_UUIDs.at(p_index))) {
                if (datav.size() == 1) {
                    setPrimitiveData(prim_UUIDs.at(p_index), label, datav.front());
                } else if (datav.size() > 1) {
                    setPrimitiveData(prim_UUIDs.at(p_index), label, datav);
                }
            }
            u++;
        }
    }

    for (pugi::xml_node prim_data = p.child("primitive_data_uint"); prim_data; prim_data = prim_data.next_sibling("primitive_data_uint")) {
        const char *label = prim_data.attribute("label").value();

        u = 0;
        for (pugi::xml_node data = prim_data.child("data"); data; data = data.next_sibling("data")) {
            uint p_index;
            if (!resolveSubPrimitiveIndex(data, u, label, p_index)) {
                break;
            }

            std::vector<uint> datav;
            if (XMLparser::parse_data_uint(data, datav) != 0 || datav.empty()) {
                helios_runtime_error("ERROR (Context::loadXML): Object member primitive data tag <primitive_data_uint> with label " + std::string(label) + " contained invalid data.");
            }

            if (doesPrimitiveExist(prim_UUIDs.at(p_index))) {
                if (datav.size() == 1) {
                    setPrimitiveData(prim_UUIDs.at(p_index), label, datav.front());
                } else if (datav.size() > 1) {
                    setPrimitiveData(prim_UUIDs.at(p_index), label, datav);
                }
            }
            u++;
        }
    }

    for (pugi::xml_node prim_data = p.child("primitive_data_float"); prim_data; prim_data = prim_data.next_sibling("primitive_data_float")) {
        const char *label = prim_data.attribute("label").value();

        u = 0;
        for (pugi::xml_node data = prim_data.child("data"); data; data = data.next_sibling("data")) {
            uint p_index;
            if (!resolveSubPrimitiveIndex(data, u, label, p_index)) {
                break;
            }

            std::vector<float> datav;
            if (XMLparser::parse_data_float(data, datav) != 0 || datav.empty()) {
                helios_runtime_error("ERROR (Context::loadXML): Object member primitive data tag <primitive_data_float> with label " + std::string(label) + " contained invalid data.");
            }

            if (doesPrimitiveExist(prim_UUIDs.at(p_index))) {
                if (datav.size() == 1) {
                    setPrimitiveData(prim_UUIDs.at(p_index), label, datav.front());
                } else if (datav.size() > 1) {
                    setPrimitiveData(prim_UUIDs.at(p_index), label, datav);
                }
            }
            u++;
        }
    }

    for (pugi::xml_node prim_data = p.child("primitive_data_double"); prim_data; prim_data = prim_data.next_sibling("primitive_data_double")) {
        const char *label = prim_data.attribute("label").value();

        u = 0;
        for (pugi::xml_node data = prim_data.child("data"); data; data = data.next_sibling("data")) {
            uint p_index;
            if (!resolveSubPrimitiveIndex(data, u, label, p_index)) {
                break;
            }

            std::vector<double> datav;
            if (XMLparser::parse_data_double(data, datav) != 0 || datav.empty()) {
                helios_runtime_error("ERROR (Context::loadXML): Object member primitive data tag <primitive_data_double> with label " + std::string(label) + " contained invalid data.");
            }

            if (doesPrimitiveExist(prim_UUIDs.at(p_index))) {
                if (datav.size() == 1) {
                    setPrimitiveData(prim_UUIDs.at(p_index), label, datav.front());
                } else if (datav.size() > 1) {
                    setPrimitiveData(prim_UUIDs.at(p_index), label, datav);
                }
            }
            u++;
        }
    }

    for (pugi::xml_node prim_data = p.child("primitive_data_vec2"); prim_data; prim_data = prim_data.next_sibling("primitive_data_vec2")) {
        const char *label = prim_data.attribute("label").value();

        u = 0;
        for (pugi::xml_node data = prim_data.child("data"); data; data = data.next_sibling("data")) {
            uint p_index;
            if (!resolveSubPrimitiveIndex(data, u, label, p_index)) {
                break;
            }

            std::vector<vec2> datav;
            if (XMLparser::parse_data_vec2(data, datav) != 0 || datav.empty()) {
                helios_runtime_error("ERROR (Context::loadXML): Object member primitive data tag <primitive_data_vec2> with label " + std::string(label) + " contained invalid data.");
            }

            if (doesPrimitiveExist(prim_UUIDs.at(p_index))) {
                if (datav.size() == 1) {
                    setPrimitiveData(prim_UUIDs.at(p_index), label, datav.front());
                } else if (datav.size() > 1) {
                    setPrimitiveData(prim_UUIDs.at(p_index), label, datav);
                }
            }
            u++;
        }
    }

    for (pugi::xml_node prim_data = p.child("primitive_data_vec3"); prim_data; prim_data = prim_data.next_sibling("primitive_data_vec3")) {
        const char *label = prim_data.attribute("label").value();

        u = 0;
        for (pugi::xml_node data = prim_data.child("data"); data; data = data.next_sibling("data")) {
            uint p_index;
            if (!resolveSubPrimitiveIndex(data, u, label, p_index)) {
                break;
            }

            std::vector<vec3> datav;
            if (XMLparser::parse_data_vec3(data, datav) != 0 || datav.empty()) {
                helios_runtime_error("ERROR (Context::loadXML): Object member primitive data tag <primitive_data_vec3> with label " + std::string(label) + " contained invalid data.");
            }

            if (doesPrimitiveExist(prim_UUIDs.at(p_index))) {
                if (datav.size() == 1) {
                    setPrimitiveData(prim_UUIDs.at(p_index), label, datav.front());
                } else if (datav.size() > 1) {
                    setPrimitiveData(prim_UUIDs.at(p_index), label, datav);
                }
            }
            u++;
        }
    }

    for (pugi::xml_node prim_data = p.child("primitive_data_vec4"); prim_data; prim_data = prim_data.next_sibling("primitive_data_vec4")) {
        const char *label = prim_data.attribute("label").value();

        u = 0;
        for (pugi::xml_node data = prim_data.child("data"); data; data = data.next_sibling("data")) {
            uint p_index;
            if (!resolveSubPrimitiveIndex(data, u, label, p_index)) {
                break;
            }

            std::vector<vec4> datav;
            if (XMLparser::parse_data_vec4(data, datav) != 0 || datav.empty()) {
                helios_runtime_error("ERROR (Context::loadXML): Object member primitive data tag <primitive_data_vec4> with label " + std::string(label) + " contained invalid data.");
            }

            if (doesPrimitiveExist(prim_UUIDs.at(p_index))) {
                if (datav.size() == 1) {
                    setPrimitiveData(prim_UUIDs.at(p_index), label, datav.front());
                } else if (datav.size() > 1) {
                    setPrimitiveData(prim_UUIDs.at(p_index), label, datav);
                }
            }
            u++;
        }
    }

    for (pugi::xml_node prim_data = p.child("primitive_data_int2"); prim_data; prim_data = prim_data.next_sibling("primitive_data_int2")) {
        const char *label = prim_data.attribute("label").value();

        u = 0;
        for (pugi::xml_node data = prim_data.child("data"); data; data = data.next_sibling("data")) {
            uint p_index;
            if (!resolveSubPrimitiveIndex(data, u, label, p_index)) {
                break;
            }

            std::vector<int2> datav;
            if (XMLparser::parse_data_int2(data, datav) != 0 || datav.empty()) {
                helios_runtime_error("ERROR (Context::loadXML): Object member primitive data tag <primitive_data_int2> with label " + std::string(label) + " contained invalid data.");
            }

            if (doesPrimitiveExist(prim_UUIDs.at(p_index))) {
                if (datav.size() == 1) {
                    setPrimitiveData(prim_UUIDs.at(p_index), label, datav.front());
                } else if (datav.size() > 1) {
                    setPrimitiveData(prim_UUIDs.at(p_index), label, datav);
                }
            }
            u++;
        }
    }

    for (pugi::xml_node prim_data = p.child("primitive_data_int3"); prim_data; prim_data = prim_data.next_sibling("primitive_data_int3")) {
        const char *label = prim_data.attribute("label").value();

        u = 0;
        for (pugi::xml_node data = prim_data.child("data"); data; data = data.next_sibling("data")) {
            uint p_index;
            if (!resolveSubPrimitiveIndex(data, u, label, p_index)) {
                break;
            }

            std::vector<int3> datav;
            if (XMLparser::parse_data_int3(data, datav) != 0 || datav.empty()) {
                helios_runtime_error("ERROR (Context::loadXML): Object member primitive data tag <primitive_data_int3> with label " + std::string(label) + " contained invalid data.");
            }

            if (doesPrimitiveExist(prim_UUIDs.at(p_index))) {
                if (datav.size() == 1) {
                    setPrimitiveData(prim_UUIDs.at(p_index), label, datav.front());
                } else if (datav.size() > 1) {
                    setPrimitiveData(prim_UUIDs.at(p_index), label, datav);
                }
            }
            u++;
        }
    }

    for (pugi::xml_node prim_data = p.child("primitive_data_int4"); prim_data; prim_data = prim_data.next_sibling("primitive_data_int4")) {
        const char *label = prim_data.attribute("label").value();

        u = 0;
        for (pugi::xml_node data = prim_data.child("data"); data; data = data.next_sibling("data")) {
            uint p_index;
            if (!resolveSubPrimitiveIndex(data, u, label, p_index)) {
                break;
            }

            std::vector<int4> datav;
            if (XMLparser::parse_data_int4(data, datav) != 0 || datav.empty()) {
                helios_runtime_error("ERROR (Context::loadXML): Object member primitive data tag <primitive_data_int4> with label " + std::string(label) + " contained invalid data.");
            }

            if (doesPrimitiveExist(prim_UUIDs.at(p_index))) {
                if (datav.size() == 1) {
                    setPrimitiveData(prim_UUIDs.at(p_index), label, datav.front());
                } else if (datav.size() > 1) {
                    setPrimitiveData(prim_UUIDs.at(p_index), label, datav);
                }
            }
            u++;
        }
    }

    for (pugi::xml_node prim_data = p.child("primitive_data_string"); prim_data; prim_data = prim_data.next_sibling("primitive_data_string")) {
        const char *label = prim_data.attribute("label").value();

        u = 0;
        for (pugi::xml_node data = prim_data.child("data"); data; data = data.next_sibling("data")) {
            uint p_index;
            if (!resolveSubPrimitiveIndex(data, u, label, p_index)) {
                break;
            }

            std::vector<std::string> datav;
            if (XMLparser::parse_data_string(data, datav) != 0 || datav.empty()) {
                helios_runtime_error("ERROR (Context::loadXML): Object member primitive data tag <primitive_data_string> with label " + std::string(label) + " contained invalid data.");
            }

            if (doesPrimitiveExist(prim_UUIDs.at(p_index))) {
                if (datav.size() == 1) {
                    setPrimitiveData(prim_UUIDs.at(p_index), label, datav.front());
                } else if (datav.size() > 1) {
                    setPrimitiveData(prim_UUIDs.at(p_index), label, datav);
                }
            }
            u++;
        }
    }
}

std::vector<uint> Context::loadXML(const char *filename, bool quiet) {
    if (!quiet) {
        std::cout << "Loading XML file: " << filename << "..." << std::flush;
    }

    std::string fn = filename;
    std::string ext = getFileExtension(filename);
    if (ext != ".xml" && ext != ".XML") {
        helios_runtime_error("failed.\n File " + fn + " is not XML format.");
    }

    // Resolve file path using unified resolution
    std::filesystem::path resolved_path = resolveFilePath(filename);
    std::string resolved_filename = resolved_path.string();

    XMLfiles.emplace_back(resolved_filename);

    uint ID;
    std::vector<uint> UUID;

    // Using "pugixml" parser.  See pugixml.org
    pugi::xml_document xmldoc;

    // load file
    pugi::xml_parse_result load_result = xmldoc.load_file(resolved_filename.c_str());

    // error checking
    if (!load_result) {
        helios_runtime_error("failed.\n XML [" + std::string(filename) + "] parsed with errors, attr value: [" + xmldoc.child("node").attribute("attr").value() + "]\nError description: " + load_result.description() +
                             "\nError offset: " + std::to_string(load_result.offset) + " characters into the file.\n");
    }

    pugi::xml_node helios = xmldoc.child("helios");

    if (helios.empty()) {
        if (!quiet) {
            std::cout << "failed." << std::endl;
        }
        helios_runtime_error("ERROR (Context::loadXML): XML file must have tag '<helios> ... </helios>' bounding all other tags.");
    }

    // if primitives are added that belong to an object, store their UUIDs here so that we can make sure their UUIDs are consistent
    std::map<uint, std::vector<uint>> object_prim_UUIDs;

    // An objID in the file identifies exactly one object. Were two object blocks to claim the same one, both would be handed the same primitive list, and reparenting those primitives to the second object
    // would leave the first empty and destroy it -- the file would load without complaint but come back short an object. Refuse the file instead.
    std::set<uint> claimed_object_prim_keys;
    auto claimObjectPrimitiveKey = [&](uint file_objID, const char *block_name) {
        if (file_objID > 0 && !claimed_object_prim_keys.insert(file_objID).second) {
            helios_runtime_error("ERROR (Context::loadXML): Object ID (objID) of " + std::to_string(file_objID) + " is claimed by more than one object block (seen again in a '" + std::string(block_name) +
                                 "' block). Each objID in the file must identify exactly one object.");
        }
    };

    WarningAggregator load_xml_warnings;

    //-------------- TIME/DATE ---------------//

    for (pugi::xml_node p = helios.child("date"); p; p = p.next_sibling("date")) {
        pugi::xml_node year_node = p.child("year");
        const char *year_str = year_node.child_value();
        int year;
        if (!parse_int(year_str, year)) {
            helios_runtime_error("ERROR (Context::loadXML): Year given in 'date' block must be an integer value.");
        }

        pugi::xml_node month_node = p.child("month");
        const char *month_str = month_node.child_value();
        int month;
        if (!parse_int(month_str, month)) {
            helios_runtime_error("ERROR (Context::loadXML): Month given in 'date' block must be an integer value.");
        }

        pugi::xml_node day_node = p.child("day");
        const char *day_str = day_node.child_value();
        int day;
        if (!parse_int(day_str, day)) {
            helios_runtime_error("ERROR (Context::loadXML): Day given in 'date' block must be an integer value.");
        }

        setDate(day, month, year);
    }

    for (pugi::xml_node p = helios.child("time"); p; p = p.next_sibling("time")) {
        pugi::xml_node hour_node = p.child("hour");
        const char *hour_str = hour_node.child_value();
        int hour;
        if (!parse_int(hour_str, hour)) {
            helios_runtime_error("ERROR (Context::loadXML): Hour given in 'time' block must be an integer value.");
        }

        pugi::xml_node minute_node = p.child("minute");
        const char *minute_str = minute_node.child_value();
        int minute;
        if (!parse_int(minute_str, minute)) {
            helios_runtime_error("ERROR (Context::loadXML): Minute given in 'time' block must be an integer value.");
        }

        pugi::xml_node second_node = p.child("second");
        const char *second_str = second_node.child_value();
        int second;
        if (!parse_int(second_str, second)) {
            helios_runtime_error("ERROR (Context::loadXML): Second given in 'time' block must be an integer value.");
        }

        setTime(second, minute, hour);
    }

    //-------------- MATERIALS ---------------//
    // Map to track legacy numeric material IDs to labels for backward compatibility
    std::map<uint, std::string> legacy_material_id_to_label;

    for (pugi::xml_node m = helios.child("materials"); m; m = m.next_sibling("materials")) {
        for (pugi::xml_node mat = m.child("material"); mat; mat = mat.next_sibling("material")) {
            std::string material_label;
            RGBAcolor color = make_RGBAcolor(0, 0, 0, 1);
            std::string texture_file;
            bool texture_override = false;

            // Check for v3 format (label="...") first
            pugi::xml_attribute label_attr = mat.attribute("label");
            if (!label_attr.empty()) {
                material_label = label_attr.value();
            } else {
                // Check for v2 format (id="N")
                pugi::xml_attribute id_attr = mat.attribute("id");
                if (!id_attr.empty()) {
                    uint matID = 0;
                    const char *id_str = id_attr.value();
                    if (!parse_uint(id_str, matID)) {
                        helios_runtime_error("ERROR (Context::loadXML): Material ID must be an unsigned integer value.");
                    }
                    // Generate label from numeric ID for backward compatibility. The numeric ID is file-scoped but the label it maps onto is global to the Context, and every v2 file numbers its materials
                    // from 1, so loading a second such file would find the label taken and mutate the first file's material in place -- recoloring geometry that has nothing to do with it. Take a fresh
                    // label on collision and record it in the per-load remap below, the way loadOBJ() already handles colliding .mtl material names.
                    material_label = "__auto_material_" + std::to_string(matID);
                    if (doesMaterialExist(material_label)) {
                        uint disambiguator = 1;
                        std::string unique_label;
                        do {
                            unique_label = "__auto_material_" + std::to_string(matID) + "_" + std::to_string(disambiguator);
                            disambiguator++;
                        } while (doesMaterialExist(unique_label));
                        material_label = unique_label;
                    }
                    legacy_material_id_to_label[matID] = material_label;
                } else {
                    helios_runtime_error("ERROR (Context::loadXML): Material must have either a 'label' or 'id' attribute.");
                }
            }

            // Color
            pugi::xml_node color_node = mat.child("color");
            if (!color_node.empty()) {
                const char *color_str = color_node.child_value();
                std::istringstream color_stream(color_str);
                std::vector<float> color_vec;
                float tmp;
                while (color_stream >> tmp) {
                    color_vec.push_back(tmp);
                }
                if (color_vec.size() == 3) {
                    color = make_RGBAcolor(color_vec.at(0), color_vec.at(1), color_vec.at(2), 1.f);
                } else if (color_vec.size() == 4) {
                    color = make_RGBAcolor(color_vec.at(0), color_vec.at(1), color_vec.at(2), color_vec.at(3));
                }
            }

            // Texture
            pugi::xml_node texture_node = mat.child("texture");
            if (!texture_node.empty()) {
                texture_file = trim_whitespace(texture_node.child_value()); // a path may contain spaces, so strip only the ends
                if (!texture_file.empty()) {
                    addTexture(texture_file.c_str());
                }
            }

            // Texture override
            pugi::xml_node override_node = mat.child("texture_override");
            if (!override_node.empty()) {
                const char *override_str = override_node.child_value();
                int override_val;
                if (parse_int(override_str, override_val)) {
                    texture_override = (override_val != 0);
                }
            }

            // Twosided flag
            uint twosided = 1; // default: two-sided
            pugi::xml_node twosided_node = mat.child("twosided_flag");
            if (!twosided_node.empty()) {
                const char *twosided_str = twosided_node.child_value();
                int twosided_val;
                if (parse_int(twosided_str, twosided_val) && twosided_val >= 0) {
                    twosided = (uint) twosided_val;
                }
            }

            // Create the material using the new label-based API
            // Use internal method to bypass reserved label check for __auto_ labels
            if (!doesMaterialExist(material_label)) {
                uint newID = currentMaterialID++;
                Material loaded_mat(newID, material_label, color, texture_file, texture_override, twosided);
                materials[newID] = loaded_mat;
                material_revision.markModified();
                material_label_to_id[material_label] = newID;
            } else {
                // Material already exists, update its properties
                setMaterialColor(material_label, color);
                if (!texture_file.empty()) {
                    setMaterialTexture(material_label, texture_file);
                }
                setMaterialTextureColorOverride(material_label, texture_override);
                setMaterialTwosidedFlag(material_label, twosided);
            }

            // Normal or bump map: a material holds one or the other
            pugi::xml_node normal_map_node = mat.child("normal_map");
            pugi::xml_node bump_map_node = mat.child("bump_map");
            if (!normal_map_node.empty() && !bump_map_node.empty()) {
                helios_runtime_error("ERROR (Context::loadXML): Material '" + material_label + "' has both a <normal_map> and a <bump_map>. A material can have one or the other, not both.");
            }
            clearMaterialNormalMap_internal(material_label);
            if (!normal_map_node.empty()) {
                const std::string normal_map_file = trim_whitespace(normal_map_node.child_value());
                float strength = 1.f;
                pugi::xml_node strength_node = mat.child("normal_map_strength");
                if (!strength_node.empty() && !parse_float(strength_node.child_value(), strength)) {
                    helios_runtime_error("ERROR (Context::loadXML): The <normal_map_strength> of material '" + material_label + "' must be a number.");
                }
                bool flip_green = false;
                pugi::xml_node flip_node = mat.child("normal_map_flip_green");
                if (!flip_node.empty()) {
                    int flip_value;
                    if (!parse_int(flip_node.child_value(), flip_value)) {
                        helios_runtime_error("ERROR (Context::loadXML): The <normal_map_flip_green> of material '" + material_label + "' must be 0 or 1.");
                    }
                    flip_green = flip_value != 0;
                }
                setMaterialNormalMap_internal(material_label, NORMAL_MAP_TANGENT_SPACE, normal_map_file, strength, flip_green);
            } else if (!bump_map_node.empty()) {
                const std::string bump_map_file = trim_whitespace(bump_map_node.child_value());
                pugi::xml_node strength_node = mat.child("bump_map_strength");
                float strength;
                if (strength_node.empty() || !parse_float(strength_node.child_value(), strength)) {
                    helios_runtime_error("ERROR (Context::loadXML): The <bump_map> of material '" + material_label + "' needs a numeric <bump_map_strength>, the displacement in texels of the full height range.");
                }
                setMaterialNormalMap_internal(material_label, NORMAL_MAP_BUMP, bump_map_file, strength, false);
            }

            // Load material data
            loadMaterialData(mat, material_label);
        }
    }

    //-------------- SPECTRAL PALETTES ---------------//
    // Read before the primitives, whose spectral textures name them
    for (pugi::xml_node palette_node = helios.child("spectral_palette"); palette_node; palette_node = palette_node.next_sibling("spectral_palette")) {
        const std::string palette_label = palette_node.attribute("label").value();
        std::vector<SpectralTextureClass> classes;
        for (pugi::xml_node class_node = palette_node.child("class"); class_node; class_node = class_node.next_sibling("class")) {
            const std::string class_ID_text = class_node.attribute("id").value();
            int class_ID = 0;
            if (!parse_int(class_ID_text.c_str(), class_ID) || class_ID != int(classes.size()) + 1) {
                helios_runtime_error("ERROR (Context::loadXML): The classes of spectral palette '" + palette_label + "' must be numbered 1, 2, ... in order by their \"id\" attribute, but class " + std::to_string(classes.size() + 1) +
                                     " has the id \"" + class_ID_text + "\".");
            }
            classes.push_back({class_node.attribute("reflectivity").value(), class_node.attribute("transmissivity").value(), class_node.attribute("provenance").value()});
        }
        addSpectralPalette(palette_label, classes);
    }

    //-------------- PATCHES ---------------//
    for (pugi::xml_node p = helios.child("patch"); p; p = p.next_sibling("patch")) {
        // * Patch Object ID * //
        uint objID = 0;
        if (XMLparser::parse_objID(p, objID) > 1) {
            helios_runtime_error("ERROR (Context::loadXML): Object ID (objID) given in 'patch' block must be a non-negative integer value.");
        }

        // * Patch Transformation Matrix * //
        float transform[16];
        int result = XMLparser::parse_transform(p, transform);
        if (result == 3) {
            helios_runtime_error("ERROR (Context::loadXML): Patch <transform> node does not contain exactly 16 data values.");
        } else if (result == 2) {
            helios_runtime_error("ERROR (Context::loadXML): Patch <transform> node contains invalid data.");
        }

        // * Patch Texture * //
        std::string texture_file;
        XMLparser::parse_texture(p, texture_file);

        // * Patch Texture (u,v) Coordinates * //
        std::vector<vec2> uv;
        if (XMLparser::parse_textureUV(p, uv) == 2) {
            helios_runtime_error("ERROR (Context::loadXML): (u,v) coordinates given in 'patch' block contain invalid data.");
        }

        // * Patch Solid Fraction * //
        float solid_fraction = -1;
        if (XMLparser::parse_solid_fraction(p, solid_fraction) == 2) {
            helios_runtime_error("ERROR (Context::loadXML): Solid fraction given in 'patch' block contains invalid data.");
        }

        // * Check for v3 material format (string label) vs v2 (numeric ID) vs legacy (color/texture) * //
        pugi::xml_node material_node = p.child("material");
        pugi::xml_node material_id_node = p.child("material_id");
        std::string material_label_from_xml;
        bool has_material = false;

        if (!material_node.empty()) {
            // v3 format: <material>label</material>
            material_label_from_xml = trim_whitespace(material_node.child_value()); // a label may contain spaces, so strip only the ends
            if (!material_label_from_xml.empty() && doesMaterialExist(material_label_from_xml)) {
                has_material = true;
                ID = addPatch(make_vec3(0, 0, 0), make_vec2(1, 1), make_SphericalCoord(0, 0), make_RGBAcolor(0, 0, 0, 1));
            }
        } else if (!material_id_node.empty()) {
            // v2 format: <material_id>N</material_id>
            uint materialID_from_xml = 0;
            const char *mat_id_str = material_id_node.child_value();
            if (parse_uint(mat_id_str, materialID_from_xml)) {
                // Look up the label for this legacy numeric ID
                auto it = legacy_material_id_to_label.find(materialID_from_xml);
                if (it != legacy_material_id_to_label.end()) {
                    material_label_from_xml = it->second;
                    has_material = true;
                    ID = addPatch(make_vec3(0, 0, 0), make_vec2(1, 1), make_SphericalCoord(0, 0), make_RGBAcolor(0, 0, 0, 1));
                }
            }
        }

        if (!has_material) {
            // Legacy format: parse color and texture
            RGBAcolor color;
            pugi::xml_node color_node = p.child("color");

            const char *color_str = color_node.child_value();
            if (strlen(color_str) == 0) {
                color = make_RGBAcolor(0, 0, 0, 1); // assume default color of black
            } else {
                color = string2RGBcolor(color_str);
            }

            // * Add the Patch * //
            if (strcmp(texture_file.c_str(), "none") == 0) { // no texture file was given
                ID = addPatch(make_vec3(0, 0, 0), make_vec2(1, 1), make_SphericalCoord(0, 0), color);
            } else { // has a texture file
                std::string texture_file_copy;
                if (solid_fraction < 1.f && solid_fraction >= 0.f) { // solid fraction was given in the XML, and is not equal to 1.0
                    texture_file_copy = texture_file;
                    texture_file = "lib/images/solid.jpg"; // load dummy solid texture to avoid re-calculating the solid fraction
                }
                if (uv.empty()) { // custom (u,v) coordinates were not given
                    ID = addPatch(make_vec3(0, 0, 0), make_vec2(1, 1), make_SphericalCoord(0, 0), texture_file.c_str());
                } else {
                    ID = addPatch(make_vec3(0, 0, 0), make_vec2(1, 1), make_SphericalCoord(0, 0), texture_file.c_str(), 0.5 * (uv.at(2) + uv.at(0)), uv.at(2) - uv.at(0));
                }
                if (solid_fraction < 1.f && solid_fraction >= 0.f) { // replace dummy texture and set the solid fraction
                    getPrimitivePointer_private(ID)->setTextureFile(texture_file_copy.c_str());
                    addTexture(texture_file_copy.c_str());
                    getPrimitivePointer_private(ID)->setSolidFraction(solid_fraction);
                }
            }
        }

        getPrimitivePointer_private(ID)->setTransformationMatrix(transform);

        // Apply texture (u,v) coordinates. The material-format branches create the patch without UVs,
        // so this must be done explicitly to preserve them across a writeXML()/loadXML() round-trip.
        if (!uv.empty()) {
            getPrimitivePointer_private(ID)->setTextureUV(uv);
        }

        // Assign material if using material format
        if (has_material && !material_label_from_xml.empty()) {
            assignMaterialToPrimitive(ID, material_label_from_xml);
        }

        // Applied after the material, since changing a primitive's texture removes this image
        const std::string patch_color_texture = trim_whitespace(p.child("color_texture").child_value());
        if (!patch_color_texture.empty()) {
            setPrimitiveColorTexture(ID, patch_color_texture);
        }
        const pugi::xml_node patch_spectral_texture = p.child("spectral_texture");
        if (!patch_spectral_texture.empty()) {
            setPrimitiveSpectralTexture(ID, trim_whitespace(patch_spectral_texture.child_value()), patch_spectral_texture.attribute("palette").value());
        }

        if (objID > 0) {
            object_prim_UUIDs[objID].push_back(ID);
        }

        if (objID == 0) {
            UUID.push_back(ID);
        }

        // * Primitive Data * //

        loadPData(p, ID);
    } // end patches

    //-------------- TRIANGLES ---------------//

    // looping over any triangles specified in XML file
    for (pugi::xml_node tri = helios.child("triangle"); tri; tri = tri.next_sibling("triangle")) {
        // * Triangle Object ID * //
        uint objID = 0;
        if (XMLparser::parse_objID(tri, objID) > 1) {
            helios_runtime_error("ERROR (Context::loadXML): Object ID (objID) given in 'triangle' block must be a non-negative integer value.");
        }

        // * Triangle Transformation Matrix * //
        float transform[16];
        int result = XMLparser::parse_transform(tri, transform);
        if (result == 3) {
            helios_runtime_error("ERROR (Context::loadXML): Triangle <transform> node does not contain exactly 16 data values.");
        } else if (result == 2) {
            helios_runtime_error("ERROR (Context::loadXML): Triangle <transform> node contains invalid data.");
        }

        // * Triangle Texture * //
        std::string texture_file;
        XMLparser::parse_texture(tri, texture_file);

        // * Triangle Texture (u,v) Coordinates * //
        std::vector<vec2> uv;
        if (XMLparser::parse_textureUV(tri, uv) == 2) {
            helios_runtime_error("ERROR (Context::loadXML): (u,v) coordinates given in 'triangle' block contain invalid data.");
        }

        // * Triangle Solid Fraction * //
        float solid_fraction = -1;
        if (XMLparser::parse_solid_fraction(tri, solid_fraction) == 2) {
            helios_runtime_error("ERROR (Context::loadXML): Solid fraction given in 'triangle' block contains invalid data.");
        }

        // * Check for v3 material format (string label) vs v2 (numeric ID) vs legacy (color/texture) * //
        pugi::xml_node material_node_tri = tri.child("material");
        pugi::xml_node material_id_node_tri = tri.child("material_id");
        std::string material_label_from_xml_tri;
        bool has_material_tri = false;

        if (!material_node_tri.empty()) {
            // v3 format: <material>label</material>
            material_label_from_xml_tri = trim_whitespace(material_node_tri.child_value()); // a label may contain spaces, so strip only the ends
            if (!material_label_from_xml_tri.empty() && doesMaterialExist(material_label_from_xml_tri)) {
                has_material_tri = true;
            }
        } else if (!material_id_node_tri.empty()) {
            // v2 format: <material_id>N</material_id>
            uint materialID_from_xml_tri = 0;
            const char *mat_id_str = material_id_node_tri.child_value();
            if (parse_uint(mat_id_str, materialID_from_xml_tri)) {
                // Look up the label for this legacy numeric ID
                auto it = legacy_material_id_to_label.find(materialID_from_xml_tri);
                if (it != legacy_material_id_to_label.end()) {
                    material_label_from_xml_tri = it->second;
                    has_material_tri = true;
                }
            }
        }

        std::vector<vec3> vert_pos;
        vert_pos.resize(3);
        vert_pos.at(0) = make_vec3(0.f, 0.f, 0.f);
        vert_pos.at(1) = make_vec3(0.f, 1.f, 0.f);
        vert_pos.at(2) = make_vec3(1.f, 1.f, 0.f);

        if (has_material_tri) {
            // Material format: create triangle with default color, will assign material below
            ID = addTriangle(vert_pos.at(0), vert_pos.at(1), vert_pos.at(2), make_RGBAcolor(0, 0, 0, 1));
        } else {
            // Legacy format: parse color and texture
            RGBAcolor color;
            pugi::xml_node color_node = tri.child("color");

            const char *color_str = color_node.child_value();
            if (strlen(color_str) == 0) {
                color = make_RGBAcolor(0, 0, 0, 1); // assume default color of black
            } else {
                color = string2RGBcolor(color_str);
            }

            // * Add the Triangle * //
            if (strcmp(texture_file.c_str(), "none") == 0 || uv.empty()) {
                ID = addTriangle(vert_pos.at(0), vert_pos.at(1), vert_pos.at(2), color);
            } else {
                std::string texture_file_copy;
                if (solid_fraction < 1.f && solid_fraction >= 0.f) { // solid fraction was given in the XML, and is not equal to 1.0
                    texture_file_copy = texture_file;
                    texture_file = "lib/images/solid.jpg"; // load dummy solid texture to avoid re-calculating the solid fraction
                }
                ID = addTriangle(vert_pos.at(0), vert_pos.at(1), vert_pos.at(2), texture_file.c_str(), uv.at(0), uv.at(1), uv.at(2));
                if (solid_fraction < 1.f && solid_fraction >= 0.f) {
                    getPrimitivePointer_private(ID)->setTextureFile(texture_file_copy.c_str());
                    addTexture(texture_file_copy.c_str());
                    getPrimitivePointer_private(ID)->setSolidFraction(solid_fraction);
                }
            }
        }

        // A triangle stores its vertices; files written since it does so carry them exactly in <vertices>. Older files give only the matrix, from which the vertices are
        // computed (to float rounding).
        pugi::xml_node vertices_node_tri = tri.child("vertices");
        if (!vertices_node_tri.empty()) {
            std::vector<vec3> vertices_xml;
            if (XMLparser::parse_data_vec3(vertices_node_tri, vertices_xml) != 0 || vertices_xml.size() != 3) {
                helios_runtime_error("ERROR (Context::loadXML): Triangle <vertices> node must contain exactly 3 vertices (9 values).");
            }
            getTrianglePointer_private(ID)->setVertices(vertices_xml.at(0), vertices_xml.at(1), vertices_xml.at(2));
        } else {
            getPrimitivePointer_private(ID)->setTransformationMatrix(transform);
        }

        // Apply texture (u,v) coordinates. The material-format branch creates the triangle without UVs,
        // so this must be done explicitly to preserve them across a writeXML()/loadXML() round-trip.
        if (!uv.empty()) {
            getPrimitivePointer_private(ID)->setTextureUV(uv);
        }

        // Assign material if using material format
        if (has_material_tri && !material_label_from_xml_tri.empty()) {
            assignMaterialToPrimitive(ID, material_label_from_xml_tri);
        }

        // Applied after the material, since changing a primitive's texture removes this image
        const std::string triangle_color_texture = trim_whitespace(tri.child("color_texture").child_value());
        if (!triangle_color_texture.empty()) {
            setPrimitiveColorTexture(ID, triangle_color_texture);
        }
        const pugi::xml_node triangle_spectral_texture = tri.child("spectral_texture");
        if (!triangle_spectral_texture.empty()) {
            setPrimitiveSpectralTexture(ID, trim_whitespace(triangle_spectral_texture.child_value()), triangle_spectral_texture.attribute("palette").value());
        }

        if (objID > 0) {
            object_prim_UUIDs[objID].push_back(ID);
        }

        if (objID == 0) {
            UUID.push_back(ID);
        }

        // * Primitive Data * //

        loadPData(tri, ID);
    }

    //-------------- VOXELS ---------------//
    for (pugi::xml_node p = helios.child("voxel"); p; p = p.next_sibling("voxel")) {
        // * Voxel Object ID * //
        uint objID = 0;
        if (XMLparser::parse_objID(p, objID) > 1) {
            helios_runtime_error("ERROR (Context::loadXML): Object ID (objID) given in 'voxel' block must be a non-negative integer value.");
        }

        // * Voxel Transformation Matrix * //
        float transform[16];
        int result = XMLparser::parse_transform(p, transform);
        if (result == 3) {
            helios_runtime_error("ERROR (Context::loadXML): Voxel <transform> node does not contain exactly 16 data values.");
        } else if (result == 2) {
            helios_runtime_error("ERROR (Context::loadXML): Voxel <transform> node contains invalid data.");
        }

        // * Voxel Solid Fraction * //
        float solid_fraction = 1;
        if (XMLparser::parse_solid_fraction(p, solid_fraction) == 2) {
            helios_runtime_error("ERROR (Context::loadXML): Solid fraction given in 'voxel' block contains invalid data.");
        }

        // * Check for v3 material format (string label) vs v2 (numeric ID) vs legacy (color/texture) * //
        pugi::xml_node material_node_vox = p.child("material");
        pugi::xml_node material_id_node_vox = p.child("material_id");
        std::string material_label_from_xml_vox;
        bool has_material_vox = false;

        if (!material_node_vox.empty()) {
            // v3 format: <material>label</material>
            material_label_from_xml_vox = trim_whitespace(material_node_vox.child_value()); // a label may contain spaces, so strip only the ends
            if (!material_label_from_xml_vox.empty() && doesMaterialExist(material_label_from_xml_vox)) {
                has_material_vox = true;
            }
        } else if (!material_id_node_vox.empty()) {
            // v2 format: <material_id>N</material_id>
            uint materialID_from_xml_vox = 0;
            const char *mat_id_str = material_id_node_vox.child_value();
            if (parse_uint(mat_id_str, materialID_from_xml_vox)) {
                // Look up the label for this legacy numeric ID
                auto it = legacy_material_id_to_label.find(materialID_from_xml_vox);
                if (it != legacy_material_id_to_label.end()) {
                    material_label_from_xml_vox = it->second;
                    has_material_vox = true;
                }
            }
        }

        if (has_material_vox) {
            // Material format: create voxel with default color, will assign material below
            ID = addVoxel(make_vec3(0, 0, 0), make_vec3(1, 1, 1), 0, make_RGBAcolor(0, 0, 0, 1));
        } else {
            // Legacy format: parse color
            RGBAcolor color;
            pugi::xml_node color_node = p.child("color");

            const char *color_str = color_node.child_value();
            if (strlen(color_str) == 0) {
                color = make_RGBAcolor(0, 0, 0, 1); // assume default color of black
            } else {
                color = string2RGBcolor(color_str);
            }

            // * Add the Voxel * //
            ID = addVoxel(make_vec3(0, 0, 0), make_vec3(1, 1, 1), 0, color);
        }

        getPrimitivePointer_private(ID)->setTransformationMatrix(transform);

        // Assign material if using material format
        if (has_material_vox && !material_label_from_xml_vox.empty()) {
            assignMaterialToPrimitive(ID, material_label_from_xml_vox);
        }

        if (objID > 0) {
            object_prim_UUIDs[objID].push_back(ID);
        }

        if (objID == 0) {
            UUID.push_back(ID);
        }

        // * Primitive Data * //

        loadPData(p, ID);
    }

    //-------------- COMPOUND OBJECTS ---------------//

    //-------------- TILES ---------------//
    for (pugi::xml_node p = helios.child("tile"); p; p = p.next_sibling("tile")) {
        // * Tile Object ID * //
        uint objID = 0;
        if (XMLparser::parse_objID(p, objID) > 1) {
            helios_runtime_error("ERROR (Context::loadXML): Object ID (objID) given in 'tile' block must be a non-negative integer value.");
        }

        claimObjectPrimitiveKey(objID, "tile");

        // * Tile Transformation Matrix * //
        float transform[16];
        int result = XMLparser::parse_transform(p, transform);
        if (result == 3) {
            helios_runtime_error("ERROR (Context::loadXML): Tile <transform> node does not contain exactly 16 data values.");
        } else if (result == 2) {
            helios_runtime_error("ERROR (Context::loadXML): Tile <transform> node contains invalid data.");
        }

        // * Tile Texture * //
        std::string texture_file;
        XMLparser::parse_texture(p, texture_file);

        // * Tile Texture (u,v) Coordinates * //
        std::vector<vec2> uv;
        if (XMLparser::parse_textureUV(p, uv) == 2) {
            helios_runtime_error("ERROR (Context::loadXML): (u,v) coordinates given in 'tile' block contain invalid data.");
        }

        // * Tile Diffuse Colors * //
        RGBAcolor color;
        pugi::xml_node color_node = p.child("color");

        const char *color_str = color_node.child_value();
        if (strlen(color_str) != 0) {
            color = string2RGBcolor(color_str);
        }

        // * Tile Subdivisions * //
        int2 subdiv;
        int result_subdiv = XMLparser::parse_subdivisions(p, subdiv);
        if (result_subdiv == 1) {
            load_xml_warnings.addWarning("missing_subdivisions_tile", "Number of subdivisions for tile was not provided. Assuming 1x1.");
            subdiv = make_int2(1, 1);
        } else if (result_subdiv == 2) {
            helios_runtime_error("ERROR (Context::loadXML): Tile <subdivisions> node contains invalid data. ");
        }

        // * Tile Texture Repeat * //
        // Optional tag: every file written before it existed lacks it, in which case the default repeat of
        // 1x1 is correct. Its absence must therefore not produce a warning, unlike <subdivisions> above.
        int2 texture_repeat = make_int2(1, 1);
        if (XMLparser::parse_texture_repeat(p, texture_repeat) == 2) {
            helios_runtime_error("ERROR (Context::loadXML): Tile <texture_repeat> node contains invalid data. ");
        }

        // Create a dummy patch in order to get the center, size, and rotation based on transformation matrix
        Patch patch(make_RGBAcolor(0, 0, 0, 0), 0, 0);
        patch.setTransformationMatrix(transform);
        //    SphericalCoord rotation = cart2sphere(patch.getNormal());
        //    rotation.elevation = rotation.zenith;

        // * Add the Tile * //
        //    if (strcmp(texture_file.c_str(), "none") == 0) {
        //      if( strlen(color_str) == 0 ){
        //        ID = addTileObject(patch.getCenter(), patch.getSize(), rotation, subdiv );
        //      }else {
        //        ID = addTileObject(patch.getCenter(), patch.getSize(), rotation, subdiv, make_RGBcolor(color.r, color.g, color.b));
        //      }
        //    } else {
        //      ID = addTileObject(patch.getCenter(), patch.getSize(), rotation, subdiv, texture_file.c_str());
        //    }

        if (strcmp(texture_file.c_str(), "none") == 0) {
            if (strlen(color_str) == 0) {
                ID = addTileObject(make_vec3(0, 0, 0), make_vec2(1, 1), nullrotation, subdiv);
            } else {
                ID = addTileObject(make_vec3(0, 0, 0), make_vec2(1, 1), nullrotation, subdiv, make_RGBcolor(color.r, color.g, color.b));
            }
        } else {
            ID = addTileObject(make_vec3(0, 0, 0), make_vec2(1, 1), nullrotation, subdiv, texture_file.c_str(), texture_repeat);
        }

        getTileObjectPointer_private(ID)->setTransformationMatrix(transform);

        setPrimitiveTransformationMatrix(getObjectPrimitiveUUIDs(ID), transform);

        // if primitives exist that were assigned to this object, delete all primitives that were just created
        if (objID > 0 && !object_prim_UUIDs.empty() && object_prim_UUIDs.find(objID) != object_prim_UUIDs.end()) {
            std::vector<uint> uuids_to_delete = getObjectPrimitiveUUIDs(ID);
            getObjectPointer_private(ID)->setPrimitiveUUIDs(object_prim_UUIDs.at(objID));
            deletePrimitive(uuids_to_delete);
            // \todo This is fairly inefficient, it would be nice to have a way to do this without having to create and delete a bunch of primitives
        }

        setPrimitiveParentObjectID(getObjectPrimitiveUUIDs(ID), ID);

        // * Tile Sub-Patch Data * //

        loadOsubPData(p, ID, load_xml_warnings);

        // * Tile Object Data * //

        loadOData(p, ID);

        std::vector<uint> childUUIDs = getObjectPrimitiveUUIDs(ID);
        UUID.insert(UUID.end(), childUUIDs.begin(), childUUIDs.end());
    } // end tiles

    //-------------- ADAPTIVE TILES ---------------//
    for (pugi::xml_node p = helios.child("adaptive_tile"); p; p = p.next_sibling("adaptive_tile")) {
        // * Adaptive Tile Object ID * //
        uint objID = 0;
        if (XMLparser::parse_objID(p, objID) > 1) {
            helios_runtime_error("ERROR (Context::loadXML): Object ID (objID) given in 'adaptive_tile' block must be a non-negative integer value.");
        }

        claimObjectPrimitiveKey(objID, "adaptive_tile");

        // Unlike a uniform tile, an adaptive tile is not regenerated from its parameters and then overwritten with the loaded primitives. Two reasons: regenerating a large adaptive tile only to delete it is expensive,
        // and the refinement predicate is evaluated with transcendental functions that are not identically rounded across platforms, so a cell whose desired level falls within one unit in the last place of an integer
        // could split differently than it did when the file was written. The primitives in the file are therefore the authority, and their absence is an error rather than something to paper over.
        if (object_prim_UUIDs.find(objID) == object_prim_UUIDs.end() || object_prim_UUIDs.at(objID).empty()) {
            helios_runtime_error("ERROR (Context::loadXML): <adaptive_tile> block with objID " + std::to_string(objID) + " does not reference any primitives in the file.");
        }

        // * Adaptive Tile Transformation Matrix * //
        float transform[16];
        int result = XMLparser::parse_transform(p, transform);
        if (result == 3) {
            helios_runtime_error("ERROR (Context::loadXML): Adaptive tile <transform> node does not contain exactly 16 data values.");
        } else if (result == 2) {
            helios_runtime_error("ERROR (Context::loadXML): Adaptive tile <transform> node contains invalid data.");
        }

        // * Adaptive Tile Texture * //
        std::string texture_file;
        XMLparser::parse_texture(p, texture_file);
        if (texture_file == "none") {
            texture_file.clear();
        }

        // * Adaptive Tile Refinement Parameters * //
        AdaptiveTileRefinement refinement;
        int result_refinement = XMLparser::parse_adaptive_refinement(p, refinement);
        if (result_refinement == 1) {
            helios_runtime_error("ERROR (Context::loadXML): Adaptive tile block with objID " + std::to_string(objID) + " is missing the required <adaptive_refinement> node.");
        } else if (result_refinement == 2) {
            helios_runtime_error("ERROR (Context::loadXML): Adaptive tile <adaptive_refinement> node contains invalid data.");
        } else if (result_refinement == 3) {
            helios_runtime_error("ERROR (Context::loadXML): Adaptive tile <adaptive_refinement> node contains less than 5 data values.");
        }

        // * Adaptive Tile Base Subdivisions * //
        int2 base_subdiv;
        int result_subdiv = XMLparser::parse_subdivisions(p, base_subdiv);
        if (result_subdiv == 1) {
            helios_runtime_error("ERROR (Context::loadXML): Adaptive tile block with objID " + std::to_string(objID) + " is missing the required <subdivisions> node.");
        } else if (result_subdiv == 2) {
            helios_runtime_error("ERROR (Context::loadXML): Adaptive tile <subdivisions> node contains invalid data.");
        }

        // * Adaptive Tile Maximum Refinement Level * //
        uint max_level = 0;
        std::string max_level_str = trim_whitespace(p.child("max_refinement_level").child_value());
        if (max_level_str.empty()) {
            helios_runtime_error("ERROR (Context::loadXML): Adaptive tile block with objID " + std::to_string(objID) + " is missing the required <max_refinement_level> node.");
        }
        if (!parse_uint(max_level_str, max_level)) {
            helios_runtime_error("ERROR (Context::loadXML): Adaptive tile <max_refinement_level> node contains invalid data.");
        }

        // * Adaptive Tile Achieved Sub-patch Size Range * //
        vec2 subpatch_size_range;
        std::string size_range_str = trim_whitespace(p.child("subpatch_size_range").child_value());
        if (size_range_str.empty()) {
            helios_runtime_error("ERROR (Context::loadXML): Adaptive tile block with objID " + std::to_string(objID) + " is missing the required <subpatch_size_range> node.");
        }
        {
            std::istringstream size_range_stream(size_range_str);
            std::vector<std::string> tmp_s(2);
            size_range_stream >> tmp_s[0];
            size_range_stream >> tmp_s[1];
            if (!parse_float(tmp_s[0], subpatch_size_range.x) || !parse_float(tmp_s[1], subpatch_size_range.y)) {
                helios_runtime_error("ERROR (Context::loadXML): Adaptive tile <subpatch_size_range> node contains invalid data.");
            }
        }

        // * Adaptive Tile Texture Repeat * //
        int2 texture_repeat = make_int2(1, 1);
        if (XMLparser::parse_texture_repeat(p, texture_repeat) == 2) {
            helios_runtime_error("ERROR (Context::loadXML): Adaptive tile <texture_repeat> node contains invalid data. ");
        }

        // The generation path validates these parameters thoroughly, but nothing regenerates geometry here, so without
        // an equivalent check a hand-edited or corrupted file produces an object that reports a negative sub-patch size
        // or an empty base grid through the public accessors as though they were legitimate.
        if (base_subdiv.x < 1 || base_subdiv.y < 1) {
            helios_runtime_error("ERROR (Context::loadXML): Adaptive tile <subdivisions> node must contain two values greater than 0.");
        } else if (refinement.subpatch_size_min <= 0.f || refinement.subpatch_size_max <= 0.f || refinement.subpatch_size_min > refinement.subpatch_size_max) {
            helios_runtime_error("ERROR (Context::loadXML): Adaptive tile <adaptive_refinement> node must specify sub-patch sizes greater than 0, with the minimum no greater than the maximum.");
        } else if (refinement.transition_exponent <= 0.f) {
            helios_runtime_error("ERROR (Context::loadXML): Adaptive tile <adaptive_refinement> node must specify a transition exponent greater than 0.");
        } else if (subpatch_size_range.x <= 0.f || subpatch_size_range.y <= 0.f || subpatch_size_range.x > subpatch_size_range.y) {
            helios_runtime_error("ERROR (Context::loadXML): Adaptive tile <subpatch_size_range> node must contain two values greater than 0, in increasing order.");
        } else if (texture_repeat.x < 1 || texture_repeat.y < 1) {
            helios_runtime_error("ERROR (Context::loadXML): Adaptive tile <texture_repeat> node must contain two values greater than 0.");
        }

        ID = addAdaptiveTileObject_fromPrimitives(object_prim_UUIDs.at(objID), refinement, base_subdiv, max_level, subpatch_size_range, texture_file.c_str(), texture_repeat);

        getAdaptiveTileObjectPointer_private(ID)->setTransformationMatrix(transform);

        // * Adaptive Tile Sub-Patch Data * //

        loadOsubPData(p, ID, load_xml_warnings);

        // * Adaptive Tile Object Data * //

        loadOData(p, ID);

        std::vector<uint> childUUIDs = object_prim_UUIDs.at(objID);
        UUID.insert(UUID.end(), childUUIDs.begin(), childUUIDs.end());
    } // end adaptive tiles

    //-------------- SPHERES ---------------//
    for (pugi::xml_node p = helios.child("sphere"); p; p = p.next_sibling("sphere")) {
        // * Sphere Object ID * //
        uint objID = 0;
        if (XMLparser::parse_objID(p, objID) > 1) {
            helios_runtime_error("ERROR (Context::loadXML): Object ID (objID) given in 'sphere' block must be a non-negative integer value.");
        }

        claimObjectPrimitiveKey(objID, "sphere");

        // objID here is the file-scoped object ID used to key object_prim_UUIDs; the Context object ID is assigned by addSphereObject below

        // * Sphere Transformation Matrix * //
        float transform[16];
        int result = XMLparser::parse_transform(p, transform);
        if (result == 3) {
            helios_runtime_error("ERROR (Context::loadXML): Sphere <transform> node does not contain exactly 16 data values.");
        } else if (result == 2) {
            helios_runtime_error("ERROR (Context::loadXML): Sphere <transform> node contains invalid data.");
        }

        // * Sphere Texture * //
        std::string texture_file;
        XMLparser::parse_texture(p, texture_file);

        // * Sphere Diffuse Colors * //
        RGBAcolor color;
        pugi::xml_node color_node = p.child("color");

        const char *color_str = color_node.child_value();
        if (strlen(color_str) != 0) {
            color = string2RGBcolor(color_str);
        }

        // * Sphere Subdivisions * //
        uint subdiv;
        int result_subdiv = XMLparser::parse_subdivisions(p, subdiv);
        if (result_subdiv == 1) {
            load_xml_warnings.addWarning("missing_subdivisions_sphere", "Number of subdivisions for sphere was not provided. Assuming 1x1.");
            subdiv = 5;
        } else if (result_subdiv == 2) {
            helios_runtime_error("ERROR (Context::loadXML): Sphere <subdivisions> node contains invalid data. ");
        }

        // Create a dummy sphere in order to get the center and radius based on transformation matrix
        std::vector<uint> empty;
        Sphere sphere(0, empty, 3, "", this);
        sphere.setTransformationMatrix(transform);

        // * Add the Sphere * //
        if (strcmp(texture_file.c_str(), "none") == 0) {
            if (strlen(color_str) == 0) {
                ID = addSphereObject(subdiv, sphere.getCenter(), sphere.getRadius());
            } else {
                ID = addSphereObject(subdiv, sphere.getCenter(), sphere.getRadius(), make_RGBcolor(color.r, color.g, color.b));
            }
        } else {
            ID = addSphereObject(subdiv, sphere.getCenter(), sphere.getRadius(), texture_file.c_str());
        }

        // if primitives exist that were assigned to this object, delete all primitives that were just created
        if (objID > 0 && object_prim_UUIDs.find(objID) != object_prim_UUIDs.end()) {
            std::vector<uint> uuids_to_delete = getObjectPrimitiveUUIDs(ID);
            getObjectPointer_private(ID)->setPrimitiveUUIDs(object_prim_UUIDs.at(objID));
            deletePrimitive(uuids_to_delete);
            //          if( !doesObjectExist(ID) ){ //if the above method deleted all primitives for this object, move on
            //            continue;
            //          }
        }

        setPrimitiveParentObjectID(getObjectPrimitiveUUIDs(ID), ID);

        // * Sphere Sub-Triangle Data * //

        loadOsubPData(p, ID, load_xml_warnings);

        // * Sphere Object Data * //

        loadOData(p, ID);

        std::vector<uint> childUUIDs = getObjectPrimitiveUUIDs(ID);
        UUID.insert(UUID.end(), childUUIDs.begin(), childUUIDs.end());
    } // end spheres

    //-------------- TUBES ---------------//
    for (pugi::xml_node p = helios.child("tube"); p; p = p.next_sibling("tube")) {
        // * Tube Object ID * //
        uint objID = 0;
        if (XMLparser::parse_objID(p, objID) > 1) {
            helios_runtime_error("ERROR (Context::loadXML): Object ID (objID) given in 'tube' block must be a non-negative integer value.");
        }

        claimObjectPrimitiveKey(objID, "tube");

        // objID here is the file-scoped object ID used to key object_prim_UUIDs; the Context object ID is assigned by addTubeObject below

        // * Tube Transformation Matrix * //
        float transform[16];
        int result = XMLparser::parse_transform(p, transform);
        if (result == 3) {
            helios_runtime_error("ERROR (Context::loadXML): Tube <transform> node does not contain exactly 16 data values.");
        } else if (result == 2) {
            helios_runtime_error("ERROR (Context::loadXML): Tube <transform> node contains invalid data.");
        }

        // * Tube Texture * //
        std::string texture_file;
        XMLparser::parse_texture(p, texture_file);

        // * Tube Subdivisions * //
        uint subdiv;
        int result_subdiv = XMLparser::parse_subdivisions(p, subdiv);
        if (result_subdiv == 1) {
            load_xml_warnings.addWarning("missing_subdivisions_tube", "Number of subdivisions for tube was not provided. Assuming 1x1.");
            subdiv = 5;
        } else if (result_subdiv == 2) {
            helios_runtime_error("ERROR (Context::loadXML): Tube <subdivisions> node contains invalid data. ");
        }

        // * Tube Nodes * //
        std::vector<vec3> nodes;
        pugi::xml_node nodes_node = p.child("nodes");
        if (XMLparser::parse_data_vec3(nodes_node, nodes) != 0 || nodes.size() < 2) {
            helios_runtime_error("ERROR (Context::loadXML): Tube <nodes> node contains invalid data. ");
        }

        // * Tube Radius * //
        std::vector<float> radii;
        pugi::xml_node radii_node = p.child("radius");
        if (XMLparser::parse_data_float(radii_node, radii) != 0 || radii.size() < 2) {
            helios_runtime_error("ERROR (Context::loadXML): Tube <radius> node contains invalid data. ");
        }

        // * Tube Color * //

        pugi::xml_node color_node = p.child("color");
        const char *color_str = color_node.child_value();

        std::vector<RGBcolor> colors;
        if (strlen(color_str) > 0) {
            std::istringstream data_stream(color_str);
            std::vector<float> tmp;
            tmp.resize(3);
            int c = 0;
            while (data_stream >> tmp.at(c)) {
                c++;
                if (c == 3) {
                    colors.push_back(make_RGBcolor(tmp.at(0), tmp.at(1), tmp.at(2)));
                    c = 0;
                }
            }
        }

        // * Add the Tube * //
        if (texture_file == "none") {
            ID = addTubeObject(subdiv, nodes, radii, colors);
        } else {
            ID = addTubeObject(subdiv, nodes, radii, texture_file.c_str());
        }

        getObjectPointer_private(ID)->setTransformationMatrix(transform);

        // if primitives exist that were assigned to this object, delete all primitives that were just created
        if (objID > 0 && object_prim_UUIDs.find(objID) != object_prim_UUIDs.end()) {
            std::vector<uint> uuids_to_delete = getObjectPrimitiveUUIDs(ID);
            getObjectPointer_private(ID)->setPrimitiveUUIDs(object_prim_UUIDs.at(objID));
            deletePrimitive(uuids_to_delete);
            //            if( !doesObjectExist(ID) ){ //if the above method deleted all primitives for this object, move on
            //              continue;
            //            }
        }

        setPrimitiveParentObjectID(getObjectPrimitiveUUIDs(ID), ID);

        // * Tube Sub-Triangle Data * //

        loadOsubPData(p, ID, load_xml_warnings);

        // * tube Object Data * //

        loadOData(p, ID);

        std::vector<uint> childUUIDs = getObjectPrimitiveUUIDs(ID);
        UUID.insert(UUID.end(), childUUIDs.begin(), childUUIDs.end());
    } // end tubes

    //-------------- BOXES ---------------//
    for (pugi::xml_node p = helios.child("box"); p; p = p.next_sibling("box")) {
        // * Box Object ID * //
        uint objID = 0;
        if (XMLparser::parse_objID(p, objID) > 1) {
            helios_runtime_error("ERROR (Context::loadXML): Object ID (objID) given in 'box' block must be a non-negative integer value.");
        }

        claimObjectPrimitiveKey(objID, "box");

        // objID here is the file-scoped object ID used to key object_prim_UUIDs; the Context object ID is assigned by addBoxObject below

        // * Box Transformation Matrix * //
        float transform[16];
        int result = XMLparser::parse_transform(p, transform);
        if (result == 3) {
            helios_runtime_error("ERROR (Context::loadXML): Box <transform> node does not contain exactly 16 data values.");
        } else if (result == 2) {
            helios_runtime_error("ERROR (Context::loadXML): Box <transform> node contains invalid data.");
        }

        // * Box Texture * //
        std::string texture_file;
        XMLparser::parse_texture(p, texture_file);

        // * Box Diffuse Colors * //
        RGBAcolor color;
        pugi::xml_node color_node = p.child("color");

        const char *color_str = color_node.child_value();
        if (strlen(color_str) != 0) {
            color = string2RGBcolor(color_str);
        }

        // * Box Subdivisions * //
        int3 subdiv;
        int result_subdiv = XMLparser::parse_subdivisions(p, subdiv);
        if (result_subdiv == 1) {
            load_xml_warnings.addWarning("missing_subdivisions_box", "Number of subdivisions for box was not provided. Assuming 1x1.");
            subdiv = make_int3(1, 1, 1);
        } else if (result_subdiv == 2) {
            helios_runtime_error("ERROR (Context::loadXML): Box <subdivisions> node contains invalid data. ");
        }

        // Create a dummy box in order to get the center and size based on transformation matrix
        std::vector<uint> empty;
        Box box(0, empty, make_int3(1, 1, 1), "", this);
        box.setTransformationMatrix(transform);

        // * Add the box * //
        if (strcmp(texture_file.c_str(), "none") == 0) {
            if (strlen(color_str) == 0) {
                ID = addBoxObject(box.getCenter(), box.getSize(), subdiv);
            } else {
                ID = addBoxObject(box.getCenter(), box.getSize(), subdiv, make_RGBcolor(color.r, color.g, color.b));
            }
        } else {
            ID = addBoxObject(box.getCenter(), box.getSize(), subdiv, texture_file.c_str());
        }

        // if primitives exist that were assigned to this object, delete all primitives that were just created
        if (objID > 0 && object_prim_UUIDs.find(objID) != object_prim_UUIDs.end()) {
            std::vector<uint> uuids_to_delete = getObjectPrimitiveUUIDs(ID);
            getObjectPointer_private(ID)->setPrimitiveUUIDs(object_prim_UUIDs.at(objID));
            deletePrimitive(uuids_to_delete);
            //            if( !doesObjectExist(ID) ){ //if the above method deleted all primitives for this object, move on
            //              continue;
            //            }
        }

        setPrimitiveParentObjectID(getObjectPrimitiveUUIDs(ID), ID);

        // * Box Sub-Patch Data * //

        loadOsubPData(p, ID, load_xml_warnings);

        // * Box Object Data * //

        loadOData(p, ID);

        std::vector<uint> childUUIDs = getObjectPrimitiveUUIDs(ID);
        UUID.insert(UUID.end(), childUUIDs.begin(), childUUIDs.end());
    } // end boxes

    //-------------- DISKS ---------------//
    for (pugi::xml_node p = helios.child("disk"); p; p = p.next_sibling("disk")) {
        // * Disk Object ID * //
        uint objID = 0;
        if (XMLparser::parse_objID(p, objID) > 1) {
            helios_runtime_error("ERROR (Context::loadXML): Object ID (objID) given in 'disk' block must be a non-negative integer value.");
        }

        claimObjectPrimitiveKey(objID, "disk");

        // objID here is the file-scoped object ID used to key object_prim_UUIDs; the Context object ID is assigned by addDiskObject below

        // * Disk Transformation Matrix * //
        float transform[16];
        int result = XMLparser::parse_transform(p, transform);
        if (result == 3) {
            helios_runtime_error("ERROR (Context::loadXML): Disk <transform> node does not contain exactly 16 data values.");
        } else if (result == 2) {
            helios_runtime_error("ERROR (Context::loadXML): Disk <transform> node contains invalid data.");
        }

        // * Disk Texture * //
        std::string texture_file;
        XMLparser::parse_texture(p, texture_file);

        // * Disk Diffuse Colors * //
        RGBAcolor color;
        pugi::xml_node color_node = p.child("color");

        const char *color_str = color_node.child_value();
        if (strlen(color_str) != 0) {
            color = string2RGBcolor(color_str);
        }

        // * Disk Subdivisions * //
        int2 subdiv;
        int result_subdiv = XMLparser::parse_subdivisions(p, subdiv);
        if (result_subdiv == 1) {
            load_xml_warnings.addWarning("missing_subdivisions_disk", "Number of subdivisions for disk was not provided. Assuming 1x1.");
            subdiv = make_int2(5, 1);
        } else if (result_subdiv == 2) {
            helios_runtime_error("ERROR (Context::loadXML): Disk <subdivisions> node contains invalid data. ");
        }

        // Create a dummy disk in order to get the center and size based on transformation matrix
        std::vector<uint> empty;
        Disk disk(0, empty, make_int2(1, 1), "", this);
        disk.setTransformationMatrix(transform);

        // * Add the disk * //
        if (strcmp(texture_file.c_str(), "none") == 0) {
            if (strlen(color_str) == 0) {
                ID = addDiskObject(subdiv, disk.getCenter(), disk.getSize(), nullrotation, RGB::red);
            } else {
                ID = addDiskObject(subdiv, disk.getCenter(), disk.getSize(), nullrotation, make_RGBcolor(color.r, color.g, color.b));
            }
        } else {
            ID = addDiskObject(subdiv, disk.getCenter(), disk.getSize(), nullrotation, texture_file.c_str());
        }

        // if primitives exist that were assigned to this object, delete all primitives that were just created
        if (objID > 0 && object_prim_UUIDs.find(objID) != object_prim_UUIDs.end()) {
            std::vector<uint> uuids_to_delete = getObjectPrimitiveUUIDs(ID);
            getObjectPointer_private(ID)->setPrimitiveUUIDs(object_prim_UUIDs.at(objID));
            deletePrimitive(uuids_to_delete);
            //            if( !doesObjectExist(ID) ){ //if the above method deleted all primitives for this object, move on
            //              continue;
            //            }
        }

        setPrimitiveParentObjectID(getObjectPrimitiveUUIDs(ID), ID);

        // * Disk Sub-Triangle Data * //

        loadOsubPData(p, ID, load_xml_warnings);

        // * Disk Object Data * //

        loadOData(p, ID);

        std::vector<uint> childUUIDs = getObjectPrimitiveUUIDs(ID);
        UUID.insert(UUID.end(), childUUIDs.begin(), childUUIDs.end());
    } // end disks

    //-------------- CONES ---------------//
    for (pugi::xml_node p = helios.child("cone"); p; p = p.next_sibling("cone")) {
        // * Cone Object ID * //
        uint objID = 0;
        if (XMLparser::parse_objID(p, objID) > 1) {
            helios_runtime_error("ERROR (Context::loadXML): Object ID (objID) given in 'cone' block must be a non-negative integer value.");
        }

        claimObjectPrimitiveKey(objID, "cone");

        // objID here is the file-scoped object ID used to key object_prim_UUIDs; the Context object ID is assigned by addConeObject below

        // * Cone Transformation Matrix * //
        float transform[16];
        int result = XMLparser::parse_transform(p, transform);
        if (result == 3) {
            helios_runtime_error("ERROR (Context::loadXML): Cone <transform> node does not contain exactly 16 data values.");
        } else if (result == 2) {
            helios_runtime_error("ERROR (Context::loadXML): Cone <transform> node contains invalid data.");
        }

        // * Cone Texture * //
        std::string texture_file;
        XMLparser::parse_texture(p, texture_file);

        // * Cone Diffuse Colors * //
        RGBAcolor color;
        pugi::xml_node color_node = p.child("color");

        const char *color_str = color_node.child_value();
        if (strlen(color_str) != 0) {
            color = string2RGBcolor(color_str);
        }

        // * Cone Subdivisions * //
        uint subdiv;
        int result_subdiv = XMLparser::parse_subdivisions(p, subdiv);
        if (result_subdiv == 1) {
            load_xml_warnings.addWarning("missing_subdivisions_cone", "Number of subdivisions for cone was not provided. Assuming 1x1.");
            subdiv = 5;
        } else if (result_subdiv == 2) {
            helios_runtime_error("ERROR (Context::loadXML): Cone <subdivisions> node contains invalid data. ");
        }

        // * Cone Nodes * //
        std::vector<vec3> nodes;
        pugi::xml_node nodes_node = p.child("nodes");
        if (XMLparser::parse_data_vec3(nodes_node, nodes) != 0 || nodes.size() != 2) {
            helios_runtime_error("ERROR (Context::loadXML): Cone <nodes> node contains invalid data. ");
        }

        // * Cone Radius * //
        std::vector<float> radii;
        pugi::xml_node radii_node = p.child("radius");
        if (XMLparser::parse_data_float(radii_node, radii) != 0 || radii.size() != 2) {
            helios_runtime_error("ERROR (Context::loadXML): Cone <radius> node contains invalid data. ");
        }

        // * Add the Cone * //
        if (texture_file == "none") {
            ID = addConeObject(subdiv, nodes.at(0), nodes.at(1), radii.at(0), radii.at(1), make_RGBcolor(color.r, color.g, color.b));
        } else {
            ID = addConeObject(subdiv, nodes.at(0), nodes.at(1), radii.at(0), radii.at(1), texture_file.c_str());
        }

        getObjectPointer_private(ID)->setTransformationMatrix(transform);

        // if primitives exist that were assigned to this object, delete all primitives that were just created
        if (objID > 0 && object_prim_UUIDs.find(objID) != object_prim_UUIDs.end()) {
            std::vector<uint> uuids_to_delete = getObjectPrimitiveUUIDs(ID);
            getObjectPointer_private(ID)->setPrimitiveUUIDs(object_prim_UUIDs.at(objID));
            deletePrimitive(uuids_to_delete);
            //          if( !doesObjectExist(ID) ){ //if the above method deleted all primitives for this object, move on
            //            continue;
            //          }
        }

        setPrimitiveParentObjectID(getObjectPrimitiveUUIDs(ID), ID);

        // * Cone Sub-Triangle Data * //

        loadOsubPData(p, ID, load_xml_warnings);

        // * Cone Object Data * //

        loadOData(p, ID);

        std::vector<uint> childUUIDs = getObjectPrimitiveUUIDs(ID);
        UUID.insert(UUID.end(), childUUIDs.begin(), childUUIDs.end());
    } // end cones

    //-------------- POLYMESH ---------------//
    for (pugi::xml_node p = helios.child("polymesh"); p; p = p.next_sibling("polymesh")) {
        // * Polymesh Object ID * //
        uint objID = 0;
        if (XMLparser::parse_objID(p, objID) > 1) {
            helios_runtime_error("ERROR (Context::loadXML): Object ID (objID) given in 'polymesh' block must be a non-negative integer value.");
        }

        claimObjectPrimitiveKey(objID, "polymesh");

        // objID here is the file-scoped object ID used to key object_prim_UUIDs; the Context object ID is assigned by addPolymeshObject below
        if (object_prim_UUIDs.find(objID) == object_prim_UUIDs.end() || object_prim_UUIDs.at(objID).empty()) {
            helios_runtime_error("ERROR (Context::loadXML): <polymesh> block with objID " + std::to_string(objID) + " does not reference any primitives in the file.");
        }

        ID = addPolymeshObject(object_prim_UUIDs.at(objID));

        setPrimitiveParentObjectID(object_prim_UUIDs.at(objID), ID);

        // * Polymesh Transformation Matrix * //
        // Written since v1.3.83; a file predating that carries none, and the matrix addPolymeshObject() derived from the primitives is kept.
        float polymesh_transform[16];
        int polymesh_transform_result = XMLparser::parse_transform(p, polymesh_transform);
        if (polymesh_transform_result == 3) {
            helios_runtime_error("ERROR (Context::loadXML): Polymesh <transform> node does not contain exactly 16 data values.");
        } else if (polymesh_transform_result == 2) {
            helios_runtime_error("ERROR (Context::loadXML): Polymesh <transform> node contains invalid data.");
        } else if (polymesh_transform_result == 0) {
            getObjectPointer_private(ID)->setTransformationMatrix(polymesh_transform);
        }

        // * Polymesh Mesh Topology * //
        // The indexed face set is not recoverable from the member primitives, so it is restored from the file when present. Faces name their primitive by position in the object's sub-primitive list, since
        // the UUIDs recorded when the file was written no longer exist.
        pugi::xml_node faces_node = p.child("faces");
        if (faces_node) {
            std::vector<vec3> mesh_vertices;
            if (XMLparser::parse_data_vec3(p.child("vertices"), mesh_vertices) != 0 || mesh_vertices.empty()) {
                helios_runtime_error("ERROR (Context::loadXML): Polymesh <vertices> node contains invalid data.");
            }

            std::vector<int3> mesh_faces;
            if (XMLparser::parse_data_int3(faces_node, mesh_faces) != 0 || mesh_faces.empty()) {
                helios_runtime_error("ERROR (Context::loadXML): Polymesh <faces> node contains invalid data.");
            }

            std::vector<uint> face_primitive_indices;
            if (XMLparser::parse_data_uint(p.child("face_primitives"), face_primitive_indices) != 0) {
                helios_runtime_error("ERROR (Context::loadXML): Polymesh <face_primitives> node contains invalid data.");
            }
            if (face_primitive_indices.size() != mesh_faces.size()) {
                helios_runtime_error("ERROR (Context::loadXML): Polymesh <face_primitives> node lists " + std::to_string(face_primitive_indices.size()) + " entries but the mesh has " + std::to_string(mesh_faces.size()) +
                                     " faces. Every face must name the member primitive it describes.");
            }

            std::vector<uint> member_UUIDs = getObjectPrimitiveUUIDs(ID);
            std::vector<uint> face_UUIDs;
            face_UUIDs.reserve(face_primitive_indices.size());
            for (uint index: face_primitive_indices) {
                if (index >= member_UUIDs.size()) {
                    helios_runtime_error("ERROR (Context::loadXML): Polymesh <face_primitives> node refers to sub-primitive " + std::to_string(index) + " but the object contains only " + std::to_string(member_UUIDs.size()) + " primitives.");
                }
                face_UUIDs.push_back(member_UUIDs.at(index));
            }

            std::vector<vec3> mesh_normals;
            VertexNormalSource normal_source = NORMAL_SOURCE_NONE;
            pugi::xml_node normals_node = p.child("vertex_normals");
            if (normals_node) {
                if (XMLparser::parse_data_vec3(normals_node, mesh_normals) != 0) {
                    helios_runtime_error("ERROR (Context::loadXML): Polymesh <vertex_normals> node contains invalid data.");
                }
                normal_source = NORMAL_SOURCE_AUTHORED;
                std::vector<int> normal_source_value;
                if (XMLparser::parse_data_int(p.child("vertex_normal_source"), normal_source_value) == 0 && normal_source_value.size() == 1 && normal_source_value.front() == NORMAL_SOURCE_COMPUTED) {
                    normal_source = NORMAL_SOURCE_COMPUTED;
                }
            }

            std::vector<vec2> mesh_uv;
            pugi::xml_node uv_node = p.child("vertex_uv");
            if (uv_node && XMLparser::parse_data_vec2(uv_node, mesh_uv) != 0) {
                helios_runtime_error("ERROR (Context::loadXML): Polymesh <vertex_uv> node contains invalid data.");
            }

            setPolymeshObjectTopology(ID, mesh_vertices, mesh_faces, face_UUIDs, mesh_normals, mesh_uv, normal_source);
        }

        // * Polymesh Sub-Primitive Data * //

        loadOsubPData(p, ID, load_xml_warnings);

        // * Polymesh Object Data * //

        loadOData(p, ID);

        std::vector<uint> childUUIDs = object_prim_UUIDs.at(objID);
        UUID.insert(UUID.end(), childUUIDs.begin(), childUUIDs.end());
    } // end polymesh

    // Every objID that appeared on a primitive must have been claimed by an object block above. An unclaimed one leaves its primitives in the Context with no parent object and, because only primitives with
    // no objID are added to the returned vector, with no handle returned to the caller either -- geometry that still renders and ray-traces but that the caller cannot address. Refuse the file instead.
    for (const auto &[file_objID, member_UUIDs]: object_prim_UUIDs) {
        if (claimed_object_prim_keys.find(file_objID) == claimed_object_prim_keys.end()) {
            helios_runtime_error("ERROR (Context::loadXML): Object ID (objID) of " + std::to_string(file_objID) + " appears on " + std::to_string(member_UUIDs.size()) +
                                 " primitive(s), but no object block in the file declares it. Every objID referenced by a primitive must have a matching object block.");
        }
    }

    //-------------- GLOBAL DATA ---------------//

    for (pugi::xml_node data = helios.child("globaldata_int"); data; data = data.next_sibling("globaldata_int")) {
        const char *label = data.attribute("label").value();

        std::vector<int> datav;
        if (XMLparser::parse_data_int(data, datav) != 0) {
            helios_runtime_error("ERROR (Context::loadXML): Global data tag <globaldata_int> with label " + std::string(label) + " contained invalid data.");
        }

        if (datav.size() == 1) {
            setGlobalData(label, datav.front());
        } else if (datav.size() > 1) {
            setGlobalData(label, datav);
        }
    }

    for (pugi::xml_node data = helios.child("globaldata_uint"); data; data = data.next_sibling("globaldata_uint")) {
        const char *label = data.attribute("label").value();

        std::vector<uint> datav;
        if (XMLparser::parse_data_uint(data, datav) != 0) {
            helios_runtime_error("ERROR (Context::loadXML): Global data tag <globaldata_uint> with label " + std::string(label) + " contained invalid data.");
        }

        if (datav.size() == 1) {
            setGlobalData(label, datav.front());
        } else if (datav.size() > 1) {
            setGlobalData(label, datav);
        }
    }

    for (pugi::xml_node data = helios.child("globaldata_float"); data; data = data.next_sibling("globaldata_float")) {
        const char *label = data.attribute("label").value();

        std::vector<float> datav;
        if (XMLparser::parse_data_float(data, datav) != 0) {
            helios_runtime_error("ERROR (Context::loadXML): Global data tag <globaldata_float> with label " + std::string(label) + " contained invalid data.");
        }

        if (datav.size() == 1) {
            setGlobalData(label, datav.front());
        } else if (datav.size() > 1) {
            setGlobalData(label, datav);
        }
    }

    for (pugi::xml_node data = helios.child("globaldata_double"); data; data = data.next_sibling("globaldata_double")) {
        const char *label = data.attribute("label").value();

        std::vector<double> datav;
        if (XMLparser::parse_data_double(data, datav) != 0) {
            helios_runtime_error("ERROR (Context::loadXML): Global data tag <globaldata_double> with label " + std::string(label) + " contained invalid data.");
        }

        if (datav.size() == 1) {
            setGlobalData(label, datav.front());
        } else if (datav.size() > 1) {
            setGlobalData(label, datav);
        }
    }

    for (pugi::xml_node data = helios.child("globaldata_vec2"); data; data = data.next_sibling("globaldata_vec2")) {
        const char *label = data.attribute("label").value();

        std::vector<vec2> datav;
        if (XMLparser::parse_data_vec2(data, datav) != 0) {
            helios_runtime_error("ERROR (Context::loadXML): Global data tag <globaldata_vec2> with label " + std::string(label) + " contained invalid data.");
        }

        if (datav.size() == 1) {
            setGlobalData(label, datav.front());
        } else if (datav.size() > 1) {
            setGlobalData(label, datav);
        }
    }

    for (pugi::xml_node data = helios.child("globaldata_vec3"); data; data = data.next_sibling("globaldata_vec3")) {
        const char *label = data.attribute("label").value();

        std::vector<vec3> datav;
        if (XMLparser::parse_data_vec3(data, datav) != 0) {
            helios_runtime_error("ERROR (Context::loadXML): Global data tag <globaldata_vec3> with label " + std::string(label) + " contained invalid data.");
        }

        if (datav.size() == 1) {
            setGlobalData(label, datav.front());
        } else if (datav.size() > 1) {
            setGlobalData(label, datav);
        }
    }

    for (pugi::xml_node data = helios.child("globaldata_vec4"); data; data = data.next_sibling("globaldata_vec4")) {
        const char *label = data.attribute("label").value();

        std::vector<vec4> datav;
        if (XMLparser::parse_data_vec4(data, datav) != 0) {
            helios_runtime_error("ERROR (Context::loadXML): Global data tag <globaldata_vec4> with label " + std::string(label) + " contained invalid data.");
        }

        if (datav.size() == 1) {
            setGlobalData(label, datav.front());
        } else if (datav.size() > 1) {
            setGlobalData(label, datav);
        }
    }

    for (pugi::xml_node data = helios.child("globaldata_int2"); data; data = data.next_sibling("globaldata_int2")) {
        const char *label = data.attribute("label").value();

        std::vector<int2> datav;
        if (XMLparser::parse_data_int2(data, datav) != 0) {
            helios_runtime_error("ERROR (Context::loadXML): Global data tag <globaldata_int2> with label " + std::string(label) + " contained invalid data.");
        }

        if (datav.size() == 1) {
            setGlobalData(label, datav.front());
        } else if (datav.size() > 1) {
            setGlobalData(label, datav);
        }
    }

    for (pugi::xml_node data = helios.child("globaldata_int3"); data; data = data.next_sibling("globaldata_int3")) {
        const char *label = data.attribute("label").value();

        std::vector<int3> datav;
        if (XMLparser::parse_data_int3(data, datav) != 0) {
            helios_runtime_error("ERROR (Context::loadXML): Global data tag <globaldata_int3> with label " + std::string(label) + " contained invalid data.");
        }

        if (datav.size() == 1) {
            setGlobalData(label, datav.front());
        } else if (datav.size() > 1) {
            setGlobalData(label, datav);
        }
    }

    for (pugi::xml_node data = helios.child("globaldata_int4"); data; data = data.next_sibling("globaldata_int4")) {
        const char *label = data.attribute("label").value();

        std::vector<int4> datav;
        if (XMLparser::parse_data_int4(data, datav) != 0) {
            helios_runtime_error("ERROR (Context::loadXML): Global data tag <globaldata_int4> with label " + std::string(label) + " contained invalid data.");
        }

        if (datav.size() == 1) {
            setGlobalData(label, datav.front());
        } else if (datav.size() > 1) {
            setGlobalData(label, datav);
        }
    }

    for (pugi::xml_node data = helios.child("globaldata_string"); data; data = data.next_sibling("globaldata_string")) {
        const char *label = data.attribute("label").value();

        std::vector<std::string> datav;
        if (XMLparser::parse_data_string(data, datav) != 0) {
            helios_runtime_error("ERROR (Context::loadXML): Global data tag <globaldata_string> with label " + std::string(label) + " contained invalid data.");
        }

        if (datav.size() == 1) {
            setGlobalData(label, datav.front());
        } else if (datav.size() > 1) {
            setGlobalData(label, datav);
        }
    }

    //-------------- TIMESERIES DATA ---------------//
    for (pugi::xml_node p = helios.child("timeseries"); p; p = p.next_sibling("timeseries")) {
        const char *label = p.attribute("label").value();

        for (pugi::xml_node d = p.child("datapoint"); d; d = d.next_sibling("datapoint")) {
            Time time;
            pugi::xml_node time_node = d.child("time");
            const char *time_str = time_node.child_value();
            if (strlen(time_str) > 0) {
                int3 time_ = string2int3(time_str);
                if (time_.x < 0 || time_.x > 23) {
                    helios_runtime_error("ERROR (Context::loadXML): Invalid hour of " + std::to_string(time_.x) + " given in timeseries. Hour must be positive and not greater than 23.");
                } else if (time_.y < 0 || time_.y > 59) {
                    helios_runtime_error("ERROR (Context::loadXML): Invalid minute of " + std::to_string(time_.y) + " given in timeseries. Minute must be positive and not greater than 59.");
                } else if (time_.z < 0 || time_.z > 59) {
                    helios_runtime_error("ERROR (Context::loadXML): Invalid second of " + std::to_string(time_.z) + " given in timeseries. Second must be positive and not greater than 59.");
                }
                time = make_Time(time_.x, time_.y, time_.z);
            } else {
                helios_runtime_error("ERROR (Context::loadXML): No time was specified for timeseries datapoint.");
            }

            Date date;
            bool date_flag = false;

            pugi::xml_node date_node = d.child("date");
            const char *date_str = date_node.child_value();
            if (strlen(date_str) > 0) {
                int3 date_ = string2int3(date_str);
                if (date_.x < 1 || date_.x > 31) {
                    helios_runtime_error("ERROR (Context::loadXML): Invalid day of month " + std::to_string(date_.x) + " given in timeseries. Day must be greater than zero and not greater than 31.");
                } else if (date_.y < 1 || date_.y > 12) {
                    helios_runtime_error("ERROR (Context::loadXML): Invalid month of " + std::to_string(date_.y) + " given in timeseries. Month must be greater than zero and not greater than 12.");
                } else if (date_.z < 1000 || date_.z > 10000) {
                    helios_runtime_error("ERROR (Context::loadXML): Invalid year of " + std::to_string(date_.z) + " given in timeseries. Year should be in YYYY format.");
                }
                date = make_Date(date_.x, date_.y, date_.z);
                date_flag = true;
            }

            pugi::xml_node Jdate_node = d.child("dateJulian");
            const char *Jdate_str = Jdate_node.child_value();
            if (strlen(Jdate_str) > 0) {
                int2 date_ = string2int2(Jdate_str);
                if (date_.x < 1 || date_.x > 366) {
                    helios_runtime_error("ERROR (Context::loadXML): Invalid Julian day of year " + std::to_string(date_.x) + " given in timeseries. Julian day must be greater than zero and not greater than 366.");
                } else if (date_.y < 1000 || date_.y > 10000) {
                    helios_runtime_error("ERROR (Context::loadXML): Invalid year of " + std::to_string(date_.y) + " given in timeseries. Year should be in YYYY format.");
                }
                date = Julian2Calendar(date_.x, date_.y);
                date_flag = true;
            }

            if (!date_flag) {
                helios_runtime_error("ERROR (Context::loadXML): No date was specified for timeseries datapoint.");
            }

            float value;
            pugi::xml_node value_node = d.child("value");
            const char *value_str = value_node.child_value();
            if (strlen(value_str) > 0) {
                if (!parse_float(value_str, value)) {
                    helios_runtime_error("ERROR (Context::loadXML): Datapoint value in 'timeseries' block must be a float value.");
                }
            } else {
                helios_runtime_error("ERROR (Context::loadXML): No value was specified for timeseries datapoint.");
            }

            addTimeseriesData(label, value, date, time);
        }
    }

    load_xml_warnings.report(std::cerr);

    if (!quiet) {
        std::cout << "done." << std::endl;
    }

    return UUID;
}

std::vector<std::string> Context::getLoadedXMLFiles() {
    return XMLfiles;
}

bool Context::scanXMLForTag(const std::string &filename, const std::string &tag, const std::string &label) {
    const std::string &fn = filename;
    std::string ext = getFileExtension(filename);
    if (ext != ".xml" && ext != ".XML") {
        helios_runtime_error("failed.\n File " + fn + " is not XML format.");
    }

    // Using "pugixml" parser.  See pugixml.org
    pugi::xml_document xmldoc;

    // load file
    const std::string resolved_path = helios::resolveFilePath(filename).string();
    pugi::xml_parse_result load_result = xmldoc.load_file(resolved_path.c_str());

    // error checking
    if (!load_result) {
        helios_runtime_error("failed.\n XML [" + filename + "] parsed with errors, attr value: [" + xmldoc.child("node").attribute("attr").value() + "]\nError description: " + load_result.description() +
                             "\nError offset: " + std::to_string(load_result.offset) + " characters into the file.\n");
    }

    pugi::xml_node helios = xmldoc.child("helios");

    if (helios.empty()) {
        return false;
    }

    for (pugi::xml_node p = helios.child(tag.c_str()); p; p = p.next_sibling(tag.c_str())) {
        const char *labelquery = p.attribute("label").value();

        if (labelquery == label || label.empty()) {
            return true;
        }
    }

    return false;
}

namespace {
    //! Escape text written into an XML file so that a parser reads back the same characters
    /**
     * \param[in] text Text to escape.
     * \param[in] attribute_value True if the text is written as a double-quoted attribute value, where a double quote must also be escaped and a parser would
     * replace a tab or line break with a space unless it is written as a character reference.
     * \return The escaped text.
     */
    std::string escapeXML(const std::string &text, bool attribute_value) {
        std::string escaped;
        escaped.reserve(text.size());
        for (char c: text) {
            if (c == '&') {
                escaped += "&amp;";
            } else if (c == '<') {
                escaped += "&lt;";
            } else if (c == '>') {
                escaped += "&gt;";
            } else if (c == '\r') {
                escaped += "&#13;"; // a parser turns a raw carriage return into a line feed, in element text as well
            } else if (attribute_value && c == '"') {
                escaped += "&quot;";
            } else if (attribute_value && c == '\t') {
                escaped += "&#9;";
            } else if (attribute_value && c == '\n') {
                escaped += "&#10;";
            } else {
                escaped += c;
            }
        }
        return escaped;
    }

    //! Text of a string data tag, read back by XMLparser::parse_data_string()
    /**
     * Each value is written in double quotes, with a backslash before any double quote or backslash, and separated from the next by a space.
     * Every value is quoted, a single one included, because unquoted text is read as values separated by whitespace, as Helios 1.3.97 and earlier wrote it.
     * Characters that are markup in XML are written as entities.
     */
    std::string formatXMLStringData(const std::vector<std::string> &values) {
        std::string text;
        for (size_t i = 0; i < values.size(); i++) {
            if (i > 0) {
                text += ' ';
            }
            text += '"';
            for (char c: values.at(i)) {
                if (c == '"' || c == '\\') {
                    text += '\\';
                }
                text += c;
            }
            text += '"';
        }
        return escapeXML(text, false);
    }
} // namespace

void Context::writeDataToXMLstream(const char *data_group, const std::vector<std::string> &data_labels, void *ptr, std::ofstream &outfile) const {
    for (const auto &label: data_labels) {
        HeliosDataType dtype = HELIOS_TYPE_INT;

        if (strcmp(data_group, "primitive") == 0) {
            dtype = ((Primitive *) ptr)->getPrimitiveDataType(label.c_str());
        } else if (strcmp(data_group, "object") == 0) {
            dtype = ((CompoundObject *) ptr)->getObjectDataType(label.c_str());
        } else if (strcmp(data_group, "material") == 0) {
            dtype = ((Material *) ptr)->getMaterialDataType(label.c_str());
        } else if (strcmp(data_group, "global") == 0) {
            dtype = getGlobalDataType(label.c_str());
        } else {
            helios_runtime_error("ERROR (Context::writeDataToXMLstream): unknown data group argument of " + std::string(data_group) + ". Must be one of primitive, object, material, or global.");
        }

        if (dtype == HELIOS_TYPE_UINT) {
            outfile << "\t<data_uint label=\"" << escapeXML(label, true) << "\">";
            std::vector<uint> data;
            if (strcmp(data_group, "primitive") == 0) {
                ((Primitive *) ptr)->getPrimitiveData(label.c_str(), data);
            } else if (strcmp(data_group, "object") == 0) {
                ((CompoundObject *) ptr)->getObjectData(label.c_str(), data);
            } else if (strcmp(data_group, "material") == 0) {
                ((Material *) ptr)->getMaterialData(label.c_str(), data);
            } else {
                getGlobalData(label.c_str(), data);
            }
            for (int j = 0; j < data.size(); j++) {
                outfile << data.at(j);
                if (j != data.size() - 1) {
                    outfile << " ";
                }
            }
            outfile << "</data_uint>" << "\n";
        } else if (dtype == HELIOS_TYPE_INT) {
            outfile << "\t<data_int label=\"" << escapeXML(label, true) << "\">";
            std::vector<int> data;
            if (strcmp(data_group, "primitive") == 0) {
                ((Primitive *) ptr)->getPrimitiveData(label.c_str(), data);
            } else if (strcmp(data_group, "object") == 0) {
                ((CompoundObject *) ptr)->getObjectData(label.c_str(), data);
            } else if (strcmp(data_group, "material") == 0) {
                ((Material *) ptr)->getMaterialData(label.c_str(), data);
            } else {
                getGlobalData(label.c_str(), data);
            }
            for (int j = 0; j < data.size(); j++) {
                outfile << data.at(j);
                if (j != data.size() - 1) {
                    outfile << " ";
                }
            }
            outfile << "</data_int>" << "\n";
        } else if (dtype == HELIOS_TYPE_FLOAT) {
            outfile << "\t<data_float label=\"" << escapeXML(label, true) << "\">";
            std::vector<float> data;
            if (strcmp(data_group, "primitive") == 0) {
                ((Primitive *) ptr)->getPrimitiveData(label.c_str(), data);
            } else if (strcmp(data_group, "object") == 0) {
                ((CompoundObject *) ptr)->getObjectData(label.c_str(), data);
            } else if (strcmp(data_group, "material") == 0) {
                ((Material *) ptr)->getMaterialData(label.c_str(), data);
            } else {
                getGlobalData(label.c_str(), data);
            }
            for (int j = 0; j < data.size(); j++) {
                outfile << data.at(j);
                if (j != data.size() - 1) {
                    outfile << " ";
                }
            }
            outfile << "</data_float>" << "\n";
        } else if (dtype == HELIOS_TYPE_DOUBLE) {
            outfile << "\t<data_double label=\"" << escapeXML(label, true) << "\">";
            std::vector<double> data;
            if (strcmp(data_group, "primitive") == 0) {
                ((Primitive *) ptr)->getPrimitiveData(label.c_str(), data);
            } else if (strcmp(data_group, "object") == 0) {
                ((CompoundObject *) ptr)->getObjectData(label.c_str(), data);
            } else if (strcmp(data_group, "material") == 0) {
                ((Material *) ptr)->getMaterialData(label.c_str(), data);
            } else {
                getGlobalData(label.c_str(), data);
            }
            const std::streamsize float_precision = outfile.precision(std::numeric_limits<double>::max_digits10);
            for (int j = 0; j < data.size(); j++) {
                outfile << data.at(j);
                if (j != data.size() - 1) {
                    outfile << " ";
                }
            }
            outfile.precision(float_precision);
            outfile << "</data_double>" << "\n";
        } else if (dtype == HELIOS_TYPE_VEC2) {
            outfile << "\t<data_vec2 label=\"" << escapeXML(label, true) << "\">";
            std::vector<vec2> data;
            if (strcmp(data_group, "primitive") == 0) {
                ((Primitive *) ptr)->getPrimitiveData(label.c_str(), data);
            } else if (strcmp(data_group, "object") == 0) {
                ((CompoundObject *) ptr)->getObjectData(label.c_str(), data);
            } else if (strcmp(data_group, "material") == 0) {
                ((Material *) ptr)->getMaterialData(label.c_str(), data);
            } else {
                getGlobalData(label.c_str(), data);
            }
            for (int j = 0; j < data.size(); j++) {
                outfile << data.at(j).x << " " << data.at(j).y;
                if (j != data.size() - 1) {
                    outfile << " ";
                }
            }
            outfile << "</data_vec2>" << "\n";
        } else if (dtype == HELIOS_TYPE_VEC3) {
            outfile << "\t<data_vec3 label=\"" << escapeXML(label, true) << "\">";
            std::vector<vec3> data;
            if (strcmp(data_group, "primitive") == 0) {
                ((Primitive *) ptr)->getPrimitiveData(label.c_str(), data);
            } else if (strcmp(data_group, "object") == 0) {
                ((CompoundObject *) ptr)->getObjectData(label.c_str(), data);
            } else if (strcmp(data_group, "material") == 0) {
                ((Material *) ptr)->getMaterialData(label.c_str(), data);
            } else {
                getGlobalData(label.c_str(), data);
            }
            for (int j = 0; j < data.size(); j++) {
                outfile << data.at(j).x << " " << data.at(j).y << " " << data.at(j).z;
                if (j != data.size() - 1) {
                    outfile << " ";
                }
            }
            outfile << "</data_vec3>" << "\n";
        } else if (dtype == HELIOS_TYPE_VEC4) {
            outfile << "\t<data_vec4 label=\"" << escapeXML(label, true) << "\">";
            std::vector<vec4> data;
            if (strcmp(data_group, "primitive") == 0) {
                ((Primitive *) ptr)->getPrimitiveData(label.c_str(), data);
            } else if (strcmp(data_group, "object") == 0) {
                ((CompoundObject *) ptr)->getObjectData(label.c_str(), data);
            } else if (strcmp(data_group, "material") == 0) {
                ((Material *) ptr)->getMaterialData(label.c_str(), data);
            } else {
                getGlobalData(label.c_str(), data);
            }
            for (int j = 0; j < data.size(); j++) {
                outfile << data.at(j).x << " " << data.at(j).y << " " << data.at(j).z << " " << data.at(j).w;
                if (j != data.size() - 1) {
                    outfile << " ";
                }
            }
            outfile << "</data_vec4>" << "\n";
        } else if (dtype == HELIOS_TYPE_INT2) {
            outfile << "\t<data_int2 label=\"" << escapeXML(label, true) << "\">";
            std::vector<int2> data;
            if (strcmp(data_group, "primitive") == 0) {
                ((Primitive *) ptr)->getPrimitiveData(label.c_str(), data);
            } else if (strcmp(data_group, "object") == 0) {
                ((CompoundObject *) ptr)->getObjectData(label.c_str(), data);
            } else if (strcmp(data_group, "material") == 0) {
                ((Material *) ptr)->getMaterialData(label.c_str(), data);
            } else {
                getGlobalData(label.c_str(), data);
            }
            for (int j = 0; j < data.size(); j++) {
                outfile << data.at(j).x << " " << data.at(j).y;
                if (j != data.size() - 1) {
                    outfile << " ";
                }
            }
            outfile << "</data_int2>" << "\n";
        } else if (dtype == HELIOS_TYPE_INT3) {
            outfile << "\t<data_int3 label=\"" << escapeXML(label, true) << "\">";
            std::vector<int3> data;
            if (strcmp(data_group, "primitive") == 0) {
                ((Primitive *) ptr)->getPrimitiveData(label.c_str(), data);
            } else if (strcmp(data_group, "object") == 0) {
                ((CompoundObject *) ptr)->getObjectData(label.c_str(), data);
            } else if (strcmp(data_group, "material") == 0) {
                ((Material *) ptr)->getMaterialData(label.c_str(), data);
            } else {
                getGlobalData(label.c_str(), data);
            }
            for (int j = 0; j < data.size(); j++) {
                outfile << data.at(j).x << " " << data.at(j).y << " " << data.at(j).z;
                if (j != data.size() - 1) {
                    outfile << " ";
                }
            }
            outfile << "</data_int3>" << "\n";
        } else if (dtype == HELIOS_TYPE_INT4) {
            outfile << "\t<data_int4 label=\"" << escapeXML(label, true) << "\">";
            std::vector<int4> data;
            if (strcmp(data_group, "primitive") == 0) {
                ((Primitive *) ptr)->getPrimitiveData(label.c_str(), data);
            } else if (strcmp(data_group, "object") == 0) {
                ((CompoundObject *) ptr)->getObjectData(label.c_str(), data);
            } else if (strcmp(data_group, "material") == 0) {
                ((Material *) ptr)->getMaterialData(label.c_str(), data);
            } else {
                getGlobalData(label.c_str(), data);
            }
            for (int j = 0; j < data.size(); j++) {
                outfile << data.at(j).x << " " << data.at(j).y << " " << data.at(j).z << " " << data.at(j).w;
                if (j != data.size() - 1) {
                    outfile << " ";
                }
            }
            outfile << "</data_int4>" << "\n";
        } else if (dtype == HELIOS_TYPE_STRING) {
            outfile << "\t<data_string label=\"" << escapeXML(label, true) << "\">";
            std::vector<std::string> data;
            if (strcmp(data_group, "primitive") == 0) {
                ((Primitive *) ptr)->getPrimitiveData(label.c_str(), data);
            } else if (strcmp(data_group, "object") == 0) {
                ((CompoundObject *) ptr)->getObjectData(label.c_str(), data);
            } else if (strcmp(data_group, "material") == 0) {
                ((Material *) ptr)->getMaterialData(label.c_str(), data);
            } else {
                getGlobalData(label.c_str(), data);
            }
            outfile << formatXMLStringData(data);
            outfile << "</data_string>" << "\n";
        }
    }
}

void Context::writeXML(const char *filename, bool quiet) const {
    // The whole Context: a material that was defined but is not assigned to anything yet is part of it too
    writeXML_private(filename, getAllUUIDs(), quiet, true);
}

void Context::writeXML_byobject(const char *filename, const std::vector<uint> &objIDs, bool quiet) const {
    for (uint objID: objIDs) {
        if (!doesObjectExist(objID)) {
            helios_runtime_error("ERROR (Context::writeXML_byobject): Object with ID of " + std::to_string(objID) + " does not exist.");
        }
    }
    writeXML(filename, getObjectPrimitiveUUIDs(objIDs), quiet);
}

void Context::writeXML(const char *filename, const std::vector<uint> &UUIDs, bool quiet) const {
    writeXML_private(filename, UUIDs, quiet, false);
}

void Context::writeXML_private(const char *filename, const std::vector<uint> &UUIDs, bool quiet, bool write_all_named_materials) const {
    if (!quiet) {
        std::cout << "Writing XML file " << filename << "..." << std::flush;
    }

    std::string xmlfilename = filename;

    if (!validateOutputPath(xmlfilename)) {
        helios_runtime_error("ERROR (Context::writeXML): Invalid output file " + xmlfilename + ".");
    }

    if (getFileName(xmlfilename).empty()) {
        helios_runtime_error("ERROR (Context::writeXML): Invalid output file " + xmlfilename + ". No file name was provided.");
    }

    auto file_extension = getFileExtension(filename);
    if (file_extension != ".xml" && file_extension != ".XML") { // append xml to file name
        xmlfilename.append(".xml");
    }

    std::vector<uint> objectIDs = getUniquePrimitiveParentObjectIDs(UUIDs, false);

    std::ofstream outfile;
    outfile.open(xmlfilename);
    if (!outfile.is_open()) {
        helios_runtime_error("ERROR (Context::writeXML): Could not open file " + xmlfilename + " for writing. Check that its directory exists and is writable.");
    }

    // Write enough significant digits that every float reads back to the same value. Double-precision data raises this to
    // the digits a double needs where it is written, then restores it.
    outfile.precision(std::numeric_limits<float>::max_digits10);

    outfile << "<?xml version=\"1.0\"?>\n\n";

    outfile << "<helios>\n\n";

    // -- materials -- //

    // Collect unique material labels used by the primitives being written
    std::set<std::string> material_labels_used;
    for (uint UUID: UUIDs) {
        if (doesPrimitiveExist(UUID)) {
            uint matID = getPrimitivePointer_private(UUID)->materialID;
            if (materials.find(matID) != materials.end()) {
                material_labels_used.insert(materials.at(matID).label);
            }
        }
    }
    if (write_all_named_materials) {
        // Materials the user added by name; the default and the automatically created ones exist only through the primitives using them
        for (const auto &material: materials) {
            const std::string &label = material.second.label;
            if (label != DEFAULT_MATERIAL_LABEL && label.rfind("__auto_", 0) != 0) {
                material_labels_used.insert(label);
            }
        }
    }

    if (!material_labels_used.empty()) {
        outfile << "   <materials>" << "\n";
        for (const std::string &label: material_labels_used) {
            if (doesMaterialExist(label)) {
                uint matID = getMaterialIDFromLabel(label);
                const Material &mat = materials.at(matID);
                outfile << "\t<material label=\"" << escapeXML(mat.label, true) << "\">" << "\n";
                outfile << "\t\t<color>" << mat.color.r << " " << mat.color.g << " " << mat.color.b << " " << mat.color.a << "</color>" << "\n";
                if (!mat.texture_file.empty()) {
                    outfile << "\t\t<texture>" << escapeXML(mat.texture_file, false) << "</texture>" << "\n";
                }
                if (mat.texture_color_overridden) {
                    outfile << "\t\t<texture_override>1</texture_override>" << "\n";
                }
                if (mat.twosided_flag != 1) { // Only write if non-default
                    outfile << "\t\t<twosided_flag>" << mat.twosided_flag << "</twosided_flag>" << "\n";
                }
                if (mat.normal_map_kind != NORMAL_MAP_NONE) {
                    // Nine significant digits, so that the strength reads back as the same float
                    std::ostringstream strength;
                    strength << std::setprecision(9) << mat.normal_map_strength;
                    if (mat.normal_map_kind == NORMAL_MAP_TANGENT_SPACE) {
                        outfile << "\t\t<normal_map>" << escapeXML(mat.normal_map_file, false) << "</normal_map>" << "\n";
                        if (mat.normal_map_strength != 1.f) {
                            outfile << "\t\t<normal_map_strength>" << strength.str() << "</normal_map_strength>" << "\n";
                        }
                        if (mat.normal_map_flip_green) {
                            outfile << "\t\t<normal_map_flip_green>1</normal_map_flip_green>" << "\n";
                        }
                    } else {
                        outfile << "\t\t<bump_map>" << escapeXML(mat.normal_map_file, false) << "</bump_map>" << "\n";
                        outfile << "\t\t<bump_map_strength>" << strength.str() << "</bump_map_strength>" << "\n";
                    }
                }
                // Write material data
                std::vector<std::string> mdata = mat.listMaterialData();
                if (!mdata.empty()) {
                    writeDataToXMLstream("material", mdata, const_cast<Material *>(&mat), outfile);
                }
                outfile << "\t</material>" << "\n";
            }
        }
        outfile << "   </materials>\n" << "\n";
    }

    // -- spectral palettes -- //

    // Only the palettes of the primitives being written, as for materials
    std::set<uint> spectral_palette_IDs_used;
    for (uint UUID: UUIDs) {
        if (doesPrimitiveExist(UUID) && getPrimitivePointer_private(UUID)->spectral_palette_ID != 0) {
            spectral_palette_IDs_used.insert(getPrimitivePointer_private(UUID)->spectral_palette_ID);
        }
    }
    for (uint palette_ID: spectral_palette_IDs_used) {
        const SpectralPalette &palette = spectral_palettes.at(palette_ID);
        outfile << "   <spectral_palette label=\"" << escapeXML(palette.label, true) << "\">" << "\n";
        for (size_t i = 0; i < palette.classes.size(); i++) {
            const SpectralTextureClass &spectral_class = palette.classes.at(i);
            outfile << "\t<class id=\"" << i + 1 << "\" reflectivity=\"" << escapeXML(spectral_class.reflectivity_spectrum, true) << "\" transmissivity=\"" << escapeXML(spectral_class.transmissivity_spectrum, true) << "\" provenance=\""
                    << escapeXML(spectral_class.provenance, true) << "\"/>" << "\n";
        }
        outfile << "   </spectral_palette>\n" << "\n";
    }

    // -- time/date -- //

    Date date = getDate();

    outfile << "   <date>" << "\n";

    outfile << "\t<day>" << date.day << "</day>" << "\n";
    outfile << "\t<month>" << date.month << "</month>" << "\n";
    outfile << "\t<year>" << date.year << "</year>" << "\n";

    outfile << "   </date>" << "\n";

    Time time = getTime();

    outfile << "   <time>" << "\n";

    outfile << "\t<hour>" << time.hour << "</hour>" << "\n";
    outfile << "\t<minute>" << time.minute << "</minute>" << "\n";
    outfile << "\t<second>" << time.second << "</second>" << "\n";

    outfile << "   </time>" << "\n";

    // -- primitives -- //

    // Write primitives in ascending UUID order rather than the (nondeterministic) order of the
    // underlying unordered_map. This makes the XML output deterministic and, because a compound
    // object's sub-primitives are created with contiguous ascending UUIDs, preserves their ordering
    // (e.g. the row-major layout of tile sub-patches) across a writeXML()/loadXML() round-trip.
    std::vector<uint> sorted_UUIDs = UUIDs;
    std::sort(sorted_UUIDs.begin(), sorted_UUIDs.end());

    for (uint UUID: sorted_UUIDs) {
        uint p = UUID;

        if (!doesPrimitiveExist(p)) {
            if (doesObjectExist(p)) {
                helios_runtime_error("ERROR (Context::writeXML): Primitive with UUID of " + std::to_string(p) + " does not exist. There is a compound object with this ID - did you mean to call Context::writeXML_byobject()?");
            } else {
                helios_runtime_error("ERROR (Context::writeXML): Primitive with UUID of " + std::to_string(p) + " does not exist.");
            }
        }

        Primitive *prim = getPrimitivePointer_private(p);

        uint parent_objID = prim->getParentObjectID();

        RGBAcolor color = prim->getColorRGBA();

        std::string texture_file = prim->getTextureFile();

        std::vector<std::string> pdata = prim->listPrimitiveData();

        // if this primitive is a member of a compound object that is "complete", don't write it to XML
        //\todo This was included to make the XML files more efficient and avoid writing all object primitives to file. However, it doesn't work in some cases because it makes it hard to figure out the primitive transformations.
        //     if( parent_objID>0 && areObjectPrimitivesComplete(parent_objID) ){
        //       continue;
        //     }

        if (prim->getType() == PRIMITIVE_TYPE_PATCH) {
            outfile << "   <patch>" << "\n";
        } else if (prim->getType() == PRIMITIVE_TYPE_TRIANGLE) {
            outfile << "   <triangle>" << "\n";
        } else if (prim->getType() == PRIMITIVE_TYPE_VOXEL) {
            outfile << "   <voxel>" << "\n";
        }

        outfile << "\t<UUID>" << p << "</UUID>" << "\n";

        if (parent_objID > 0) {
            outfile << "\t<objID>" << parent_objID << "</objID>" << "\n";
        }

        // Write material label (v3 format)
        if (materials.find(prim->materialID) != materials.end()) {
            outfile << "\t<material>" << escapeXML(materials.at(prim->materialID).label, false) << "</material>" << "\n";
        }

        if (prim->color_texture_ID != 0) {
            outfile << "\t<color_texture>" << escapeXML(color_texture_files.at(prim->color_texture_ID), false) << "</color_texture>" << "\n";
        }

        if (prim->spectral_class_map_ID != 0) {
            outfile << "\t<spectral_texture palette=\"" << escapeXML(spectral_palettes.at(prim->spectral_palette_ID).label, true) << "\">" << escapeXML(spectral_texture_class_maps.at(prim->spectral_class_map_ID).file, false) << "</spectral_texture>" << "\n";
        }

        if (!pdata.empty()) {
            writeDataToXMLstream("primitive", pdata, prim, outfile);
        }

        // Patches
        if (prim->getType() == PRIMITIVE_TYPE_PATCH) {
            Patch *patch = getPatchPointer_private(p);
            float transform[16];
            prim->getTransformationMatrix(transform);

            outfile << "\t<transform>";
            for (float i: transform) {
                outfile << i << " ";
            }
            outfile << "</transform>" << "\n";
            std::vector<vec2> uv = patch->getTextureUV();
            if (!uv.empty()) {
                outfile << "\t<textureUV>";
                for (int i = 0; i < uv.size(); i++) {
                    outfile << uv.at(i).x << " " << uv.at(i).y;
                    if (i != uv.size() - 1) {
                        outfile << " ";
                    }
                }
                outfile << "</textureUV>" << "\n";
            }
            if (primitiveTextureHasTransparencyChannel(p)) {
                outfile << "\t<solid_fraction>" << getPrimitiveSolidFraction(p) << "</solid_fraction>\n";
            }
            outfile << "   </patch>" << "\n";

            // Triangles
        } else if (prim->getType() == PRIMITIVE_TYPE_TRIANGLE) {
            float transform[16];
            prim->getTransformationMatrix(transform);

            // The matrix lets earlier versions read the file; the vertices, which the triangle stores, are read back exactly
            outfile << "\t<transform>";
            for (float i: transform) {
                outfile << i << " ";
            }
            outfile << "</transform>" << "\n";
            const std::vector<vec3> triangle_vertices = prim->getVertices();
            outfile << "\t<vertices>";
            for (size_t i = 0; i < triangle_vertices.size(); i++) {
                outfile << triangle_vertices[i].x << " " << triangle_vertices[i].y << " " << triangle_vertices[i].z << (i + 1 < triangle_vertices.size() ? " " : "");
            }
            outfile << "</vertices>" << "\n";

            std::vector<vec2> uv = getTrianglePointer_private(p)->getTextureUV();
            if (!uv.empty()) {
                outfile << "\t<textureUV>";
                for (int i = 0; i < uv.size(); i++) {
                    outfile << uv.at(i).x << " " << uv.at(i).y;
                    if (i != uv.size() - 1) {
                        outfile << " ";
                    }
                }
                outfile << "</textureUV>" << "\n";
            }
            if (primitiveTextureHasTransparencyChannel(p)) {
                outfile << "\t<solid_fraction>" << getPrimitiveSolidFraction(p) << "</solid_fraction>\n";
            }
            outfile << "   </triangle>" << "\n";

            // Voxels
        } else if (prim->getType() == PRIMITIVE_TYPE_VOXEL) {
            float transform[16];
            prim->getTransformationMatrix(transform);

            outfile << "\t<transform>";
            for (float i: transform) {
                outfile << i << " ";
            }
            outfile << "</transform>" << "\n";
            if (primitiveTextureHasTransparencyChannel(p)) {
                outfile << "\t<solid_fraction>" << getPrimitiveSolidFraction(p) << "</solid_fraction>\n";
            }

            outfile << "   </voxel>" << "\n";
        }
    }

    // -- objects -- //

    for (auto o: objectIDs) {
        // The object IDs come from the parent recorded on each primitive, which is not checked against the object registry anywhere along the way. A primitive naming an object that no longer exists would
        // otherwise surface here as a bare unordered_map::at failure with nothing to act on.
        if (!doesObjectExist(o)) {
            helios_runtime_error("ERROR (Context::writeXML): One or more primitives being written name parent object " + std::to_string(o) +
                                 ", which does not exist in the Context. Detach them with "
                                 "Context::setPrimitiveParentObjectID(UUID, 0) or delete them before writing.");
        }
        CompoundObject *obj = objects.at(o);

        std::string texture_file = obj->getTextureFile();

        std::vector<std::string> odata = obj->listObjectData();

        if (obj->getObjectType() == OBJECT_TYPE_TILE) {
            outfile << "   <tile>" << "\n";
        } else if (obj->getObjectType() == OBJECT_TYPE_ADAPTIVE_TILE) {
            outfile << "   <adaptive_tile>" << "\n";
        } else if (obj->getObjectType() == OBJECT_TYPE_BOX) {
            outfile << "   <box>" << "\n";
        } else if (obj->getObjectType() == OBJECT_TYPE_CONE) {
            outfile << "   <cone>" << "\n";
        } else if (obj->getObjectType() == OBJECT_TYPE_DISK) {
            outfile << "   <disk>" << "\n";
        } else if (obj->getObjectType() == OBJECT_TYPE_SPHERE) {
            outfile << "   <sphere>" << "\n";
        } else if (obj->getObjectType() == OBJECT_TYPE_TUBE) {
            outfile << "   <tube>" << "\n";
        } else if (obj->getObjectType() == OBJECT_TYPE_POLYMESH) {
            outfile << "   <polymesh>" << "\n";
        }

        outfile << "\t<objID>" << o << "</objID>" << "\n";
        if (obj->hasTexture()) {
            outfile << "\t<texture>" << escapeXML(texture_file, false) << "</texture>" << "\n";
        }

        if (!odata.empty()) {
            writeDataToXMLstream("object", odata, obj, outfile);
        }

        std::vector<std::string> pdata_labels;
        std::vector<HeliosDataType> pdata_types;
        // Sub-primitive data below is indexed by position within the primitives actually written for this object, which is the list loadXML() will rebuild for it: the members of this object present in the
        // written set, in the ascending-UUID order the primitive blocks were emitted in above. Members that are not being written -- hidden, or outside a caller-specified selection -- must be skipped
        // entirely, since emitting them would shift the index of every later member and record data for primitives the file does not contain.
        std::vector<uint> primitiveUUIDs;
        for (uint UUID: obj->getPrimitiveUUIDs()) {
            if (std::binary_search(sorted_UUIDs.begin(), sorted_UUIDs.end(), UUID)) {
                primitiveUUIDs.push_back(UUID);
            }
        }
        std::sort(primitiveUUIDs.begin(), primitiveUUIDs.end());
        for (uint UUID: primitiveUUIDs) {
            std::vector<std::string> labels = getPrimitivePointer_private(UUID)->listPrimitiveData();
            for (const auto &label: labels) {
                if (find(pdata_labels.begin(), pdata_labels.end(), label) == pdata_labels.end()) {
                    pdata_labels.push_back(label);
                    pdata_types.push_back(getPrimitiveDataType(label.c_str()));
                }
            }
        }
        for (size_t l = 0; l < pdata_labels.size(); l++) {
            if (pdata_types.at(l) == HELIOS_TYPE_FLOAT) {
                outfile << "\t<primitive_data_float " << "label=\"" << escapeXML(pdata_labels.at(l), true) << "\">" << "\n";
                for (size_t p = 0; p < primitiveUUIDs.size(); p++) {
                    if (doesPrimitiveDataExist(primitiveUUIDs.at(p), pdata_labels.at(l).c_str())) {
                        std::vector<float> data;
                        getPrimitiveData(primitiveUUIDs.at(p), pdata_labels.at(l).c_str(), data);
                        outfile << "\t\t<data label=\"" << p << "\"> ";
                        for (float i: data) {
                            outfile << i << " ";
                        }
                        outfile << " </data>" << "\n";
                    }
                }
                outfile << "\t</primitive_data_float>" << "\n";
            } else if (pdata_types.at(l) == HELIOS_TYPE_DOUBLE) {
                outfile << "\t<primitive_data_double " << "label=\"" << escapeXML(pdata_labels.at(l), true) << "\">" << "\n";
                for (size_t p = 0; p < primitiveUUIDs.size(); p++) {
                    if (doesPrimitiveDataExist(primitiveUUIDs.at(p), pdata_labels.at(l).c_str())) {
                        std::vector<double> data;
                        getPrimitiveData(primitiveUUIDs.at(p), pdata_labels.at(l).c_str(), data);
                        outfile << "\t\t<data label=\"" << p << "\"> ";
                        const std::streamsize float_precision = outfile.precision(std::numeric_limits<double>::max_digits10);
                        for (double i: data) {
                            outfile << i << " ";
                        }
                        outfile.precision(float_precision);
                        outfile << " </data>" << "\n";
                    }
                }
                outfile << "\t</primitive_data_double>" << "\n";
            } else if (pdata_types.at(l) == HELIOS_TYPE_UINT) {
                outfile << "\t<primitive_data_uint " << "label=\"" << escapeXML(pdata_labels.at(l), true) << "\">" << "\n";
                for (size_t p = 0; p < primitiveUUIDs.size(); p++) {
                    if (doesPrimitiveDataExist(primitiveUUIDs.at(p), pdata_labels.at(l).c_str())) {
                        std::vector<uint> data;
                        getPrimitiveData(primitiveUUIDs.at(p), pdata_labels.at(l).c_str(), data);
                        outfile << "\t\t<data label=\"" << p << "\"> ";
                        for (unsigned int i: data) {
                            outfile << i << " ";
                        }
                        outfile << " </data>" << "\n";
                    }
                }
                outfile << "\t</primitive_data_uint>" << "\n";
            } else if (pdata_types.at(l) == HELIOS_TYPE_INT) {
                outfile << "\t<primitive_data_int " << "label=\"" << escapeXML(pdata_labels.at(l), true) << "\">" << "\n";
                for (size_t p = 0; p < primitiveUUIDs.size(); p++) {
                    if (doesPrimitiveDataExist(primitiveUUIDs.at(p), pdata_labels.at(l).c_str())) {
                        std::vector<int> data;
                        getPrimitiveData(primitiveUUIDs.at(p), pdata_labels.at(l).c_str(), data);
                        outfile << "\t\t<data label=\"" << p << "\"> ";
                        for (int i: data) {
                            outfile << i << " ";
                        }
                        outfile << " </data>" << "\n";
                    }
                }
                outfile << "\t</primitive_data_int>" << "\n";
            } else if (pdata_types.at(l) == HELIOS_TYPE_INT2) {
                outfile << "\t<primitive_data_int2 " << "label=\"" << escapeXML(pdata_labels.at(l), true) << "\">" << "\n";
                for (size_t p = 0; p < primitiveUUIDs.size(); p++) {
                    if (doesPrimitiveDataExist(primitiveUUIDs.at(p), pdata_labels.at(l).c_str())) {
                        std::vector<int2> data;
                        getPrimitiveData(primitiveUUIDs.at(p), pdata_labels.at(l).c_str(), data);
                        outfile << "\t\t<data label=\"" << p << "\"> ";
                        for (auto &i: data) {
                            outfile << i.x << " " << i.y << " ";
                        }
                        outfile << " </data>" << "\n";
                    }
                }
                outfile << "\t</primitive_data_int2>" << "\n";
            } else if (pdata_types.at(l) == HELIOS_TYPE_INT3) {
                outfile << "\t<primitive_data_int3 " << "label=\"" << escapeXML(pdata_labels.at(l), true) << "\">" << "\n";
                for (size_t p = 0; p < primitiveUUIDs.size(); p++) {
                    if (doesPrimitiveDataExist(primitiveUUIDs.at(p), pdata_labels.at(l).c_str())) {
                        std::vector<int3> data;
                        getPrimitiveData(primitiveUUIDs.at(p), pdata_labels.at(l).c_str(), data);
                        outfile << "\t\t<data label=\"" << p << "\"> ";
                        for (auto &i: data) {
                            outfile << i.x << " " << i.y << " " << i.z << " ";
                        }
                        outfile << " </data>" << "\n";
                    }
                }
                outfile << "\t</primitive_data_int3>" << "\n";
            } else if (pdata_types.at(l) == HELIOS_TYPE_INT4) {
                outfile << "\t<primitive_data_int4 " << "label=\"" << escapeXML(pdata_labels.at(l), true) << "\">" << "\n";
                for (size_t p = 0; p < primitiveUUIDs.size(); p++) {
                    if (doesPrimitiveDataExist(primitiveUUIDs.at(p), pdata_labels.at(l).c_str())) {
                        std::vector<int4> data;
                        getPrimitiveData(primitiveUUIDs.at(p), pdata_labels.at(l).c_str(), data);
                        outfile << "\t\t<data label=\"" << p << "\"> ";
                        for (auto &i: data) {
                            outfile << i.x << " " << i.y << " " << i.z << " " << i.w << " ";
                        }
                        outfile << " </data>" << "\n";
                    }
                }
                outfile << "\t</primitive_data_int4>" << "\n";
            } else if (pdata_types.at(l) == HELIOS_TYPE_VEC2) {
                outfile << "\t<primitive_data_vec2 " << "label=\"" << escapeXML(pdata_labels.at(l), true) << "\">" << "\n";
                for (size_t p = 0; p < primitiveUUIDs.size(); p++) {
                    if (doesPrimitiveDataExist(primitiveUUIDs.at(p), pdata_labels.at(l).c_str())) {
                        std::vector<vec2> data;
                        getPrimitiveData(primitiveUUIDs.at(p), pdata_labels.at(l).c_str(), data);
                        outfile << "\t\t<data label=\"" << p << "\"> ";
                        for (auto &i: data) {
                            outfile << i.x << " " << i.y << " ";
                        }
                        outfile << " </data>" << "\n";
                    }
                }
                outfile << "\t</primitive_data_vec2>" << "\n";
            } else if (pdata_types.at(l) == HELIOS_TYPE_VEC3) {
                outfile << "\t<primitive_data_vec3 " << "label=\"" << escapeXML(pdata_labels.at(l), true) << "\">" << "\n";
                for (size_t p = 0; p < primitiveUUIDs.size(); p++) {
                    if (doesPrimitiveDataExist(primitiveUUIDs.at(p), pdata_labels.at(l).c_str())) {
                        std::vector<vec3> data;
                        getPrimitiveData(primitiveUUIDs.at(p), pdata_labels.at(l).c_str(), data);
                        outfile << "\t\t<data label=\"" << p << "\"> ";
                        for (auto &i: data) {
                            outfile << i.x << " " << i.y << " " << i.z << " ";
                        }
                        outfile << " </data>" << "\n";
                    }
                }
                outfile << "\t</primitive_data_vec3>" << "\n";
            } else if (pdata_types.at(l) == HELIOS_TYPE_VEC4) {
                outfile << "\t<primitive_data_vec4 " << "label=\"" << escapeXML(pdata_labels.at(l), true) << "\">" << "\n";
                for (size_t p = 0; p < primitiveUUIDs.size(); p++) {
                    if (doesPrimitiveDataExist(primitiveUUIDs.at(p), pdata_labels.at(l).c_str())) {
                        std::vector<vec4> data;
                        getPrimitiveData(primitiveUUIDs.at(p), pdata_labels.at(l).c_str(), data);
                        outfile << "\t\t<data label=\"" << p << "\"> ";
                        for (auto &i: data) {
                            outfile << i.x << " " << i.y << " " << i.z << " " << i.w << " ";
                        }
                        outfile << " </data>" << "\n";
                    }
                }
                outfile << "\t</primitive_data_vec4>" << "\n";
            } else if (pdata_types.at(l) == HELIOS_TYPE_STRING) {
                outfile << "\t<primitive_data_string " << "label=\"" << escapeXML(pdata_labels.at(l), true) << "\">" << "\n";
                for (size_t p = 0; p < primitiveUUIDs.size(); p++) {
                    if (doesPrimitiveDataExist(primitiveUUIDs.at(p), pdata_labels.at(l).c_str())) {
                        std::vector<std::string> data;
                        getPrimitiveData(primitiveUUIDs.at(p), pdata_labels.at(l).c_str(), data);
                        outfile << "\t\t<data label=\"" << p << "\"> " << formatXMLStringData(data) << " </data>" << "\n";
                    }
                }
                outfile << "\t</primitive_data_string>" << "\n";
            }
        }

        // Tiles
        if (obj->getObjectType() == OBJECT_TYPE_TILE) {
            Tile *tile = getTileObjectPointer_private(o);

            float transform[16];
            tile->getTransformationMatrix(transform);

            int2 subdiv = tile->getSubdivisionCount();
            outfile << "\t<subdivisions>" << subdiv.x << " " << subdiv.y << "</subdivisions>" << "\n";

            // Written only when it differs from the default, so that files containing no tiled textures are
            // unchanged by the introduction of this tag.
            int2 texture_repeat = tile->getTextureRepeat();
            if (tile->hasTexture() && texture_repeat != make_int2(1, 1)) {
                outfile << "\t<texture_repeat>" << texture_repeat.x << " " << texture_repeat.y << "</texture_repeat>" << "\n";
            }

            outfile << "\t<transform> ";
            for (float i: transform) {
                outfile << i << " ";
            }
            outfile << "</transform>" << "\n";

            outfile << "   </tile>" << "\n";

            // Adaptive tiles
        } else if (obj->getObjectType() == OBJECT_TYPE_ADAPTIVE_TILE) {
            AdaptiveTile *tile = getAdaptiveTileObjectPointer_private(o);

            float transform[16];
            tile->getTransformationMatrix(transform);

            const AdaptiveTileRefinement refinement = tile->getRefinement();
            outfile << "\t<adaptive_refinement>" << refinement.target.x << " " << refinement.target.y << " " << refinement.subpatch_size_min << " " << refinement.subpatch_size_max << " "
                    << refinement.transition_exponent << "</adaptive_refinement>" << "\n";

            // The base grid, maximum level and achieved size range are all derived from the refinement parameters when the object is built, but they are written out rather than re-derived on load so that a later change
            // to the sizing heuristic cannot silently reinterpret an existing file.
            int2 base_subdiv = tile->getBaseSubdivisionCount();
            outfile << "\t<subdivisions>" << base_subdiv.x << " " << base_subdiv.y << "</subdivisions>" << "\n";

            outfile << "\t<max_refinement_level>" << tile->getMaxRefinementLevel() << "</max_refinement_level>" << "\n";

            vec2 size_range = tile->getSubpatchSizeRange();
            outfile << "\t<subpatch_size_range>" << size_range.x << " " << size_range.y << "</subpatch_size_range>" << "\n";

            int2 texture_repeat = tile->getTextureRepeat();
            if (tile->hasTexture() && texture_repeat != make_int2(1, 1)) {
                outfile << "\t<texture_repeat>" << texture_repeat.x << " " << texture_repeat.y << "</texture_repeat>" << "\n";
            }

            outfile << "\t<transform> ";
            for (float i: transform) {
                outfile << i << " ";
            }
            outfile << "</transform>" << "\n";

            outfile << "   </adaptive_tile>" << "\n";

            // Spheres
        } else if (obj->getObjectType() == OBJECT_TYPE_SPHERE) {
            Sphere *sphere = getSphereObjectPointer_private(o);

            float transform[16];
            sphere->getTransformationMatrix(transform);

            outfile << "\t<transform> ";
            for (float i: transform) {
                outfile << i << " ";
            }
            outfile << "</transform>" << "\n";

            uint subdiv = sphere->getSubdivisionCount();
            outfile << "\t<subdivisions> " << subdiv << " </subdivisions>" << "\n";

            outfile << "   </sphere>" << "\n";

            // Tubes
        } else if (obj->getObjectType() == OBJECT_TYPE_TUBE) {
            Tube *tube = getTubeObjectPointer_private(o);

            float transform[16];
            tube->getTransformationMatrix(transform);

            outfile << "\t<transform> ";
            for (float i: transform) {
                outfile << i << " ";
            }
            outfile << "</transform>" << "\n";

            uint subdiv = tube->getSubdivisionCount();
            outfile << "\t<subdivisions> " << subdiv << " </subdivisions>" << "\n";

            // The transformation matrix is written separately above, and loadXML() rebuilds the tube from these nodes and radii before applying it. They must therefore be written in the object's local frame:
            // writing the values reported by getNodes() and getNodeRadii(), which already have the transformation applied, would make loading apply it a second time.
            const std::vector<vec3> &nodes = tube->nodes;
            const std::vector<float> &radius = tube->radius;

            assert(nodes.size() == radius.size());
            outfile << "\t<nodes> " << "\n";
            for (auto &node: nodes) {
                outfile << "\t\t" << node.x << " " << node.y << " " << node.z << "\n";
            }
            outfile << "\t</nodes> " << "\n";
            outfile << "\t<radius> " << "\n";
            for (float radiu: radius) {
                outfile << "\t\t" << radiu << "\n";
            }
            outfile << "\t</radius> " << "\n";

            if (texture_file.empty()) {
                std::vector<RGBcolor> colors = tube->getNodeColors();

                outfile << "\t<color> " << "\n";
                for (auto &color: colors) {
                    outfile << "\t\t" << color.r << " " << color.g << " " << color.b << "\n";
                }
                outfile << "\t</color> " << "\n";
            }

            outfile << "   </tube>" << "\n";

            // Boxes
        } else if (obj->getObjectType() == OBJECT_TYPE_BOX) {
            Box *box = getBoxObjectPointer_private(o);

            float transform[16];
            box->getTransformationMatrix(transform);

            outfile << "\t<transform> ";
            for (float i: transform) {
                outfile << i << " ";
            }
            outfile << "</transform>" << "\n";

            int3 subdiv = box->getSubdivisionCount();
            outfile << "\t<subdivisions> " << subdiv.x << " " << subdiv.y << " " << subdiv.z << " </subdivisions>" << "\n";

            outfile << "   </box>" << "\n";

            // Disks
        } else if (obj->getObjectType() == OBJECT_TYPE_DISK) {
            Disk *disk = getDiskObjectPointer_private(o);

            float transform[16];
            disk->getTransformationMatrix(transform);

            outfile << "\t<transform> ";
            for (float i: transform) {
                outfile << i << " ";
            }
            outfile << "</transform>" << "\n";

            int2 subdiv = disk->getSubdivisionCount();
            outfile << "\t<subdivisions> " << subdiv.x << " " << subdiv.y << " </subdivisions>" << "\n";

            outfile << "   </disk>" << "\n";

            // Cones
        } else if (obj->getObjectType() == OBJECT_TYPE_CONE) {
            Cone *cone = getConeObjectPointer_private(o);

            float transform[16];
            cone->getTransformationMatrix(transform);

            outfile << "\t<transform> ";
            for (float i: transform) {
                outfile << i << " ";
            }
            outfile << "</transform>" << "\n";

            uint subdiv = cone->getSubdivisionCount();
            outfile << "\t<subdivisions> " << subdiv << " </subdivisions>" << "\n";

            // As for the tube above, these are written in the object's local frame because loadXML() applies the transformation matrix on top of them.
            const std::vector<vec3> &nodes = cone->nodes;
            const std::vector<float> &radius = cone->radii;

            assert(nodes.size() == radius.size());
            outfile << "\t<nodes> " << "\n";
            for (auto &node: nodes) {
                outfile << "\t\t" << node.x << " " << node.y << " " << node.z << "\n";
            }
            outfile << "\t</nodes> " << "\n";
            outfile << "\t<radius> " << "\n";
            for (float radiu: radius) {
                outfile << "\t\t" << radiu << "\n";
            }
            outfile << "\t</radius> " << "\n";

            outfile << "   </cone>" << "\n";

            // Polymesh
        } else if (obj->getObjectType() == OBJECT_TYPE_POLYMESH) {
            float transform[16];
            obj->getTransformationMatrix(transform);
            outfile << "\t<transform> ";
            for (float i: transform) {
                outfile << i << " ";
            }
            outfile << "</transform>" << "\n";

            // A polymesh is rebuilt from its member primitives, which carry the geometry, but the indexed face set that records which of those primitives share which vertices is not recoverable from them --
            // reloading without it degrades a closed mesh to a triangle soup whose every edge is a boundary edge. Faces reference member primitives by their position in the written sub-primitive list rather
            // than by UUID, since UUIDs are reallocated on load.
            std::vector<vec3> mesh_vertices = getPolymeshObjectVertices(o);
            std::vector<int3> mesh_faces = getPolymeshObjectFaces(o);
            if (!mesh_faces.empty()) {
                std::map<uint, size_t> primitive_index;
                for (size_t i = 0; i < primitiveUUIDs.size(); i++) {
                    primitive_index[primitiveUUIDs.at(i)] = i;
                }

                // A face whose primitive is not being written cannot be reconstructed, so the mesh topology is only written when the file contains every primitive the face set refers to.
                bool faces_complete = true;
                std::vector<size_t> face_primitive_indices;
                face_primitive_indices.reserve(mesh_faces.size());
                for (size_t f = 0; f < mesh_faces.size(); f++) {
                    uint face_UUID = getPolymeshObjectPrimitiveUUIDForFace(o, f);
                    if (primitive_index.find(face_UUID) == primitive_index.end()) {
                        faces_complete = false;
                        break;
                    }
                    face_primitive_indices.push_back(primitive_index.at(face_UUID));
                }

                if (faces_complete) {
                    outfile << "\t<vertices>" << "\n";
                    for (const vec3 &vertex: mesh_vertices) {
                        outfile << "\t\t" << vertex.x << " " << vertex.y << " " << vertex.z << "\n";
                    }
                    outfile << "\t</vertices>" << "\n";

                    outfile << "\t<faces>" << "\n";
                    for (const int3 &face: mesh_faces) {
                        outfile << "\t\t" << face.x << " " << face.y << " " << face.z << "\n";
                    }
                    outfile << "\t</faces>" << "\n";

                    outfile << "\t<face_primitives> ";
                    for (size_t index: face_primitive_indices) {
                        outfile << index << " ";
                    }
                    outfile << "</face_primitives>" << "\n";

                    std::vector<vec3> mesh_normals = getPolymeshObjectVertexNormals(o);
                    if (!mesh_normals.empty()) {
                        outfile << "\t<vertex_normals>" << "\n";
                        for (const vec3 &normal: mesh_normals) {
                            outfile << "\t\t" << normal.x << " " << normal.y << " " << normal.z << "\n";
                        }
                        outfile << "\t</vertex_normals>" << "\n";
                        outfile << "\t<vertex_normal_source>" << static_cast<int>(getPolymeshObjectVertexNormalSource(o)) << "</vertex_normal_source>" << "\n";
                    }

                    std::vector<vec2> mesh_uv = getPolymeshObjectVertexUV(o);
                    if (!mesh_uv.empty()) {
                        outfile << "\t<vertex_uv>" << "\n";
                        for (const vec2 &uv: mesh_uv) {
                            outfile << "\t\t" << uv.x << " " << uv.y << "\n";
                        }
                        outfile << "\t</vertex_uv>" << "\n";
                    }
                }
            }

            outfile << "   </polymesh>" << "\n";
        }
    }


    // -- global data -- //

    for (const auto &iter: globaldata) {
        std::string label = iter.first;
        GlobalData data = iter.second;
        HeliosDataType type = data.type;
        if (type == HELIOS_TYPE_UINT) {
            outfile << "   <globaldata_uint label=\"" << escapeXML(label, true) << "\">";
            for (size_t i = 0; i < data.size; i++) {
                outfile << data.global_data_uint.at(i);
                if (i != data.size - 1) {
                    outfile << " ";
                }
            }
            outfile << "</globaldata_uint>" << "\n";
        } else if (type == HELIOS_TYPE_INT) {
            outfile << "   <globaldata_int label=\"" << escapeXML(label, true) << "\">";
            for (size_t i = 0; i < data.size; i++) {
                outfile << data.global_data_int.at(i);
                if (i != data.size - 1) {
                    outfile << " ";
                }
            }
            outfile << "</globaldata_int>" << "\n";
        } else if (type == HELIOS_TYPE_FLOAT) {
            outfile << "   <globaldata_float label=\"" << escapeXML(label, true) << "\">";
            for (size_t i = 0; i < data.size; i++) {
                outfile << data.global_data_float.at(i);
                if (i != data.size - 1) {
                    outfile << " ";
                }
            }
            outfile << "</globaldata_float>" << "\n";
        } else if (type == HELIOS_TYPE_DOUBLE) {
            outfile << "   <globaldata_double label=\"" << escapeXML(label, true) << "\">";
            const std::streamsize float_precision = outfile.precision(std::numeric_limits<double>::max_digits10);
            for (size_t i = 0; i < data.size; i++) {
                outfile << data.global_data_double.at(i);
                if (i != data.size - 1) {
                    outfile << " ";
                }
            }
            outfile.precision(float_precision);
            outfile << "</globaldata_double>" << "\n";
        } else if (type == HELIOS_TYPE_VEC2) {
            outfile << "   <globaldata_vec2 label=\"" << escapeXML(label, true) << "\">" << "\n";
            for (size_t i = 0; i < data.size; i++) {
                outfile << "      " << data.global_data_vec2.at(i).x << " " << data.global_data_vec2.at(i).y << "\n";
            }
            outfile << "   </globaldata_vec2>" << "\n";
        } else if (type == HELIOS_TYPE_VEC3) {
            outfile << "   <globaldata_vec3 label=\"" << escapeXML(label, true) << "\">" << "\n";
            for (size_t i = 0; i < data.size; i++) {
                outfile << "      " << data.global_data_vec3.at(i).x << " " << data.global_data_vec3.at(i).y << " " << data.global_data_vec3.at(i).z << "\n";
            }
            outfile << "   </globaldata_vec3>" << "\n";
        } else if (type == HELIOS_TYPE_VEC4) {
            outfile << "   <globaldata_vec4 label=\"" << escapeXML(label, true) << "\">" << "\n";
            for (size_t i = 0; i < data.size; i++) {
                outfile << "      " << data.global_data_vec4.at(i).x << " " << data.global_data_vec4.at(i).y << " " << data.global_data_vec4.at(i).z << " " << data.global_data_vec4.at(i).w << "\n";
            }
            outfile << "   </globaldata_vec4>" << "\n";
        } else if (type == HELIOS_TYPE_INT2) {
            outfile << "   <globaldata_int2 label=\"" << escapeXML(label, true) << "\">" << "\n";
            for (size_t i = 0; i < data.size; i++) {
                outfile << "      " << data.global_data_int2.at(i).x << " " << data.global_data_int2.at(i).y << "\n";
            }
            outfile << "   </globaldata_int2>" << "\n";
        } else if (type == HELIOS_TYPE_INT3) {
            outfile << "   <globaldata_int3 label=\"" << escapeXML(label, true) << "\">" << "\n";
            for (size_t i = 0; i < data.size; i++) {
                outfile << "      " << data.global_data_int3.at(i).x << " " << data.global_data_int3.at(i).y << " " << data.global_data_int3.at(i).z << "\n";
            }
            outfile << "   </globaldata_int3>" << "\n";
        } else if (type == HELIOS_TYPE_INT4) {
            outfile << "   <globaldata_int4 label=\"" << escapeXML(label, true) << "\">" << "\n";
            for (size_t i = 0; i < data.size; i++) {
                outfile << "      " << data.global_data_int4.at(i).x << " " << data.global_data_int4.at(i).y << " " << data.global_data_int4.at(i).z << " " << data.global_data_int4.at(i).w << "\n";
            }
            outfile << "   </globaldata_int4>" << "\n";
        } else if (type == HELIOS_TYPE_STRING) {
            outfile << "   <globaldata_string label=\"" << escapeXML(label, true) << "\">";
            outfile << formatXMLStringData(data.global_data_string);
            outfile << "</globaldata_string>" << "\n";
        }
    }

    // -- timeseries -- //

    for (const auto &iter: timeseries_data) {
        std::string label = iter.first;

        std::vector<float> data = iter.second;
        std::vector<double> dateval = timeseries_datevalue.at(label);

        assert(data.size() == dateval.size());

        outfile << "   <timeseries label=\"" << escapeXML(label, true) << "\">" << "\n";

        for (size_t i = 0; i < data.size(); i++) {
            Date a_date = queryTimeseriesDate(label.c_str(), i);
            Time a_time = queryTimeseriesTime(label.c_str(), i);

            outfile << "\t<datapoint>" << "\n";

            outfile << "\t   <date>" << a_date.day << " " << a_date.month << " " << a_date.year << "</date>" << "\n";

            outfile << "\t   <time>" << a_time.hour << " " << a_time.minute << " " << a_time.second << "</time>" << "\n";

            outfile << "\t   <value>" << data.at(i) << "</value>" << "\n";

            outfile << "\t</datapoint>" << "\n";
        }

        outfile << "   </timeseries>" << "\n";
    }

    // ----------------- //

    outfile << "\n</helios>\n";

    outfile.close();
    if (outfile.fail()) {
        helios_runtime_error("ERROR (Context::writeXML): Writing file " + xmlfilename + " failed before it was complete (the disk may be full).");
    }

    if (!quiet) {
        std::cout << "done." << std::endl;
    }
}

std::vector<uint> Context::loadPLY(const char *filename, bool silent) {
    return loadPLY(filename, nullorigin, 0, nullrotation, RGB::blue, "YUP", silent);
}

std::vector<uint> Context::loadPLY(const char *filename, const vec3 &origin, float height, const std::string &upaxis, bool silent) {
    return loadPLY(filename, origin, height, make_SphericalCoord(0, 0), RGB::blue, upaxis, silent);
}

std::vector<uint> Context::loadPLY(const char *filename, const vec3 &origin, float height, const SphericalCoord &rotation, const std::string &upaxis, bool silent) {
    return loadPLY(filename, origin, height, rotation, RGB::blue, upaxis, silent);
}

std::vector<uint> Context::loadPLY(const char *filename, const vec3 &origin, float height, const RGBcolor &default_color, const std::string &upaxis, bool silent) {
    return loadPLY(filename, origin, height, make_SphericalCoord(0, 0), default_color, upaxis, silent);
}

std::vector<uint> Context::loadPLY(const char *filename, const vec3 &origin, float height, const SphericalCoord &rotation, const RGBcolor &default_color, const std::string &upaxis, bool silent) {
    if (!silent) {
        std::cout << "Reading PLY file " << filename << "..." << std::flush;
    }

    std::string fn = filename;
    std::string ext = getFileExtension(filename);
    if (ext != ".ply" && ext != ".PLY") {
        helios_runtime_error("ERROR (Context::loadPLY): File " + fn + " is not PLY format.");
    }

    if (upaxis != "XUP" && upaxis != "YUP" && upaxis != "ZUP") {
        helios_runtime_error("ERROR (Context::loadPLY): " + upaxis + " is not a valid up-axis. Please specify a value of XUP, YUP, or ZUP.");
    }

    std::string line, prop;

    uint vertexCount = 0, faceCount = 0;

    std::vector<vec3> vertices;
    std::vector<std::vector<int>> faces;
    std::vector<RGBcolor> colors;
    std::vector<vec3> normals;
    std::vector<std::string> properties;

    bool ifColor = false;
    bool ifNormal = false;

    // Resolve file path using unified resolution
    std::filesystem::path resolved_path = resolveFilePath(filename);
    std::string resolved_filename = resolved_path.string();

    std::ifstream inputPly;
    inputPly.open(resolved_filename);

    if (!inputPly.is_open()) {
        helios_runtime_error("ERROR (Context::loadPLY): Couldn't open " + std::string(filename));
    }

    //--- read header info -----//

    // first line should always be 'ply'
    inputPly >> line;
    if ("ply" != line) {
        helios_runtime_error("ERROR (Context::loadPLY): " + std::string(filename) + " is not a PLY file.");
    }

    // read format
    inputPly >> line;
    if ("format" != line) {
        helios_runtime_error("ERROR (Context::loadPLY): could not determine data format of " + std::string(filename));
    }

    inputPly >> line;
    if ("ascii" != line) {
        helios_runtime_error("ERROR (Context::loadPLY): Only ASCII data types are supported.");
    }

    std::string temp_string;

    // Properties are recorded per element: 'properties' holds the scalar properties of the vertex element, in file
    // order, and face_properties holds every property of the face element together with whether it is a list. The
    // vertex reader consumes exactly the vertex properties, and the face reader consumes exactly the face properties,
    // so a scalar property declared on the face element (e.g. 'property int flags') neither shifts the vertex rows
    // nor is left behind to be misread as the next face's vertex count.
    std::string current_element;
    std::vector<std::pair<std::string, bool>> face_properties; // (name, is_list)

    while ("end_header" != line) {
        if (!(inputPly >> line)) {
            helios_runtime_error("ERROR (Context::loadPLY): Reached the end of " + std::string(filename) + " before the 'end_header' line was found. The header is incomplete or the file is truncated.");
        }

        if ("comment" == line) {
            getline(inputPly, line);
        } else if ("element" == line) {
            inputPly >> line;
            current_element = line;

            if ("vertex" == line) {
                inputPly >> temp_string;
                if (!parse_uint(temp_string, vertexCount)) {
                    helios_runtime_error("ERROR (Context::loadPLY): PLY file read failed. Vertex count value should be a non-negative integer.");
                }
            } else if ("face" == line) {
                inputPly >> temp_string;
                if (!parse_uint(temp_string, faceCount)) {
                    helios_runtime_error("ERROR (Context::loadPLY): PLY file read failed. Face count value should be a non-negative integer.");
                }
            }
        } else if ("property" == line) {
            inputPly >> line; // type
            const bool is_list = ("list" == line);
            if (is_list) {
                inputPly >> temp_string >> temp_string; // count type, index type
            }
            inputPly >> prop; // property name

            if (current_element == "vertex") {
                if (is_list) {
                    helios_runtime_error("ERROR (Context::loadPLY): List properties of the vertex element are not supported (property '" + prop + "').");
                }
                properties.push_back(prop);
            } else if (current_element == "face") {
                face_properties.emplace_back(prop, is_list);
            }
            // Properties of any other element are ignored, as before.
        }
    }

    for (auto &property: properties) {
        if (property == "red") {
            ifColor = true;
        } else if (property == "nx") {
            ifNormal = true;
        }
    }
    if (!silent) {
        std::cout << "forming " << faceCount << " triangles..." << std::flush;
    }

    vertices.resize(vertexCount);
    colors.resize(vertexCount);
    faces.resize(faceCount);
    if (ifNormal) {
        normals.resize(vertexCount);
    }


    //--- read vertices ----//

    for (uint row = 0; row < vertexCount; row++) {
        for (auto &property: properties) {
            if (property == "x") {
                inputPly >> temp_string;
                float x;
                if (!parse_float(temp_string, x)) {
                    helios_runtime_error("ERROR (Context::loadPLY): X value for vertex " + std::to_string(row) + " is invalid and could not be read.");
                }
                if (upaxis == "XUP") {
                    vertices.at(row).z = x;
                } else if (upaxis == "YUP") {
                    vertices.at(row).y = x;
                } else if (upaxis == "ZUP") {
                    vertices.at(row).x = x;
                }
            } else if (property == "y") {
                inputPly >> temp_string;
                float y;
                if (!parse_float(temp_string, y)) {
                    helios_runtime_error("ERROR (Context::loadPLY): Y value for vertex " + std::to_string(row) + " is invalid and could not be read.");
                }
                if (upaxis == "XUP") {
                    vertices.at(row).x = y;
                } else if (upaxis == "YUP") {
                    vertices.at(row).z = y;
                } else if (upaxis == "ZUP") {
                    vertices.at(row).y = y;
                }
            } else if (property == "z") {
                inputPly >> temp_string;
                float z;
                if (!parse_float(temp_string, z)) {
                    helios_runtime_error("ERROR (Context::loadPLY): Z value for vertex " + std::to_string(row) + " is invalid and could not be read.");
                }
                if (upaxis == "XUP") {
                    vertices.at(row).y = z;
                } else if (upaxis == "YUP") {
                    vertices.at(row).x = z;
                } else if (upaxis == "ZUP") {
                    vertices.at(row).z = z;
                }
            } else if (property == "nx") {
                inputPly >> temp_string;
                float nx;
                if (!parse_float(temp_string, nx)) {
                    helios_runtime_error("ERROR (Context::loadPLY): nx normal value for vertex " + std::to_string(row) + " is invalid and could not be read.");
                }
                // Normals are permuted onto the Helios axes exactly as the vertex coordinates are, so that they stay aligned with the geometry.
                if (upaxis == "XUP") {
                    normals.at(row).z = nx;
                } else if (upaxis == "YUP") {
                    normals.at(row).y = nx;
                } else if (upaxis == "ZUP") {
                    normals.at(row).x = nx;
                }
            } else if (property == "ny") {
                inputPly >> temp_string;
                float ny;
                if (!parse_float(temp_string, ny)) {
                    helios_runtime_error("ERROR (Context::loadPLY): ny normal value for vertex " + std::to_string(row) + " is invalid and could not be read.");
                }
                if (upaxis == "XUP") {
                    normals.at(row).x = ny;
                } else if (upaxis == "YUP") {
                    normals.at(row).z = ny;
                } else if (upaxis == "ZUP") {
                    normals.at(row).y = ny;
                }
            } else if (property == "nz") {
                inputPly >> temp_string;
                float nz;
                if (!parse_float(temp_string, nz)) {
                    helios_runtime_error("ERROR (Context::loadPLY): nz normal value for vertex " + std::to_string(row) + " is invalid and could not be read.");
                }
                if (upaxis == "XUP") {
                    normals.at(row).y = nz;
                } else if (upaxis == "YUP") {
                    normals.at(row).x = nz;
                } else if (upaxis == "ZUP") {
                    normals.at(row).z = nz;
                }
            } else if (property == "red") {
                inputPly >> temp_string;
                if (!parse_float(temp_string, colors.at(row).r)) {
                    helios_runtime_error("ERROR (Context::loadPLY): red color value for vertex " + std::to_string(row) + " is invalid and could not be read.");
                }
                colors.at(row).r /= 255.f;
            } else if (property == "green") {
                inputPly >> temp_string;
                if (!parse_float(temp_string, colors.at(row).g)) {
                    helios_runtime_error("ERROR (Context::loadPLY): green color value for vertex " + std::to_string(row) + " is invalid and could not be read.");
                }
                colors.at(row).g /= 255.f;
            } else if (property == "blue") {
                inputPly >> temp_string;
                if (!parse_float(temp_string, colors.at(row).b)) {
                    helios_runtime_error("ERROR (Context::loadPLY): blue color value for vertex " + std::to_string(row) + " is invalid and could not be read.");
                }
                colors.at(row).b /= 255.f;
            } else {
                inputPly >> line;
            }
        }

        if (inputPly.eof()) {
            helios_runtime_error("ERROR (Context::loadPLY): Read past end of file while reading vertices. Vertex count specified in header may be incorrect.");
        }
    }

    // determine bounding box

    vec3 boxmin = make_vec3(10000, 10000, 10000);
    vec3 boxmax = make_vec3(-10000, -10000, -10000);

    for (uint row = 0; row < vertexCount; row++) {
        if (vertices.at(row).x < boxmin.x) {
            boxmin.x = vertices.at(row).x;
        }
        if (vertices.at(row).y < boxmin.y) {
            boxmin.y = vertices.at(row).y;
        }
        if (vertices.at(row).z < boxmin.z) {
            boxmin.z = vertices.at(row).z;
        }

        if (vertices.at(row).x > boxmax.x) {
            boxmax.x = vertices.at(row).x;
        }
        if (vertices.at(row).y > boxmax.y) {
            boxmax.y = vertices.at(row).y;
        }
        if (vertices.at(row).z > boxmax.z) {
            boxmax.z = vertices.at(row).z;
        }
    }

    // center PLY object at `origin' and scale to have height `height'
    float scl = 1.f;
    if (height > 0.f) {
        scl = height / (boxmax.z - boxmin.z);
    }
    for (uint row = 0; row < vertexCount; row++) {
        vertices.at(row).z -= boxmin.z;

        vertices.at(row).x *= scl;
        vertices.at(row).y *= scl;
        vertices.at(row).z *= scl;

        vertices.at(row) = rotatePoint(vertices.at(row), rotation) + origin;

        if (ifNormal) {
            // Only the rotation affects a direction: the translation does not, and the PLY scaling is uniform so it cannot tilt the normal off the surface.
            normals.at(row) = rotatePoint(normals.at(row), rotation);
            const float magnitude = normals.at(row).magnitude();
            if (magnitude > 0.f) {
                normals.at(row) = normals.at(row) / magnitude;
            }
        }
    }

    //--- read faces ----//

    uint v, ID;
    std::vector<uint> UUID;
    std::vector<int3> mesh_faces;
    std::vector<uint> mesh_face_UUIDs;
    bool face_element_has_index_list = false;
    for (const auto &face_property: face_properties) {
        if (face_property.second) {
            face_element_has_index_list = true;
            break;
        }
    }
    if (faceCount > 0 && !face_element_has_index_list) {
        helios_runtime_error("ERROR (Context::loadPLY): The face element of " + std::string(filename) + " declares no list property holding the vertex indices of each face.");
    }

    for (uint row = 0; row < faceCount; row++) {
        // Consume the face row property by property. The first list property is the vertex index list; any scalar
        // property, and any further list property, is read and discarded.
        bool indices_read = false;
        for (const auto &face_property: face_properties) {
            if (!face_property.second) {
                inputPly >> temp_string;
                continue;
            }

            inputPly >> temp_string;
            uint list_length;
            if (!parse_uint(temp_string, list_length)) {
                helios_runtime_error("ERROR (Context::loadPLY): Length of list property '" + face_property.first + "' for face " + std::to_string(row) + " should be a non-negative integer.");
            }

            if (indices_read) {
                for (uint i = 0; i < list_length; i++) {
                    inputPly >> temp_string;
                }
                continue;
            }

            v = list_length;
            faces.at(row).resize(v);
            for (uint i = 0; i < v; i++) {
                inputPly >> temp_string;
                if (!parse_int(temp_string, faces.at(row).at(i))) {
                    helios_runtime_error("ERROR (Context::loadPLY): Vertex index for face " + std::to_string(row) + " is invalid and could not be read.");
                }
            }
            indices_read = true;
        }

        // Add triangles to context

        for (uint t = 2; t < v; t++) {
            RGBcolor color;
            if (ifColor) {
                color = colors.at(faces.at(row).front());
            } else {
                color = default_color;
            }

            vec3 v0 = vertices.at(faces.at(row).front());
            vec3 v1 = vertices.at(faces.at(row).at(t - 1));
            vec3 v2 = vertices.at(faces.at(row).at(t));

            if ((v0 - v1).magnitude() < 1e-10f || (v0 - v2).magnitude() < 1e-10f || (v1 - v2).magnitude() < 1e-10f) {
                continue;
            }

            // Additional check for triangle area to avoid near-degenerate triangles
            float triangle_area = calculateTriangleArea(v0, v1, v2);
            if (triangle_area < MIN_TRIANGLE_AREA_THRESHOLD) {
                continue;
            }

            ID = addTriangle(v0, v1, v2, color);

            UUID.push_back(ID);
            // Record the shared-vertex indices of this triangle so the connectivity already present in the PLY file is retained rather than discarded.
            mesh_faces.push_back(make_int3(faces.at(row).front(), faces.at(row).at(t - 1), faces.at(row).at(t)));
            mesh_face_UUIDs.push_back(ID);
        }

        if (inputPly.eof()) {
            helios_runtime_error("ERROR (Context::loadPLY): Read past end of file while reading faces. Face count specified in header may be incorrect.");
        }
    }

    // Group the loaded triangles into a polymesh object so the vertex-facet connectivity in the source file survives, along with any authored vertex normals.
    if (!UUID.empty()) {
        uint polymesh_ObjID = addPolymeshObject(UUID);
        getPolymeshObjectPointer_private(polymesh_ObjID)->setTopology(vertices, mesh_faces, mesh_face_UUIDs, normals, {}, ifNormal ? NORMAL_SOURCE_AUTHORED : NORMAL_SOURCE_NONE);

        // See the equivalent block in loadOBJ(): a mesh whose file supplied no normals would otherwise shade
        // faceted, so generate them from the connectivity attached above.
        if (!ifNormal) {
            computePolymeshObjectVertexNormals(polymesh_ObjID, default_import_crease_angle_degrees);
        }
    }

    if (!silent) {
        std::cout << "done." << std::endl;
    }

    return UUID;
}

void Context::writePLY(const char *filename) const {
    writePLY(filename, getAllUUIDs());
}

void Context::writePLY(const char *filename, const std::vector<uint> &UUIDs) const {
    // Validate file name / extension
    std::string fname{filename ? filename : ""};

    const auto dotPos = fname.find_last_of('.');
    const std::string ext = (dotPos != std::string::npos) ? fname.substr(dotPos) : "";

    auto ciEqual = [](const char a, const char b) { return std::tolower(a) == std::tolower(b); };
    bool isPly = (ext.size() == 4) && ciEqual(ext[1], 'p') && ciEqual(ext[2], 'l') && ciEqual(ext[3], 'y');

    if (!isPly) {
        helios_runtime_error("ERROR (Context::writePLY) Invalid file extension for " + fname + ". Expected a file ending in '.ply'.");
    }

    // Try to open the output file
    std::ofstream PLYfile;
    PLYfile.open(fname, std::ios::out | std::ios::trunc);

    if (!PLYfile.is_open()) {
        helios_runtime_error("ERROR (Context::writePLY) Unable to open " + fname + " for writing.");
    }

    PLYfile << "ply" << std::endl << "format ascii 1.0" << std::endl << "comment Helios generated" << std::endl;

    std::vector<int3> faces;
    std::vector<vec3> verts;
    std::vector<RGBcolor> colors;

    size_t vertex_count = 0;

    // A triangle belonging to a polymesh that retains its connectivity is written against the mesh's shared vertices, so a vertex used by several faces is emitted once and referenced by index. The mesh
    // accessors transform and return the whole vertex array on each call, so the result is cached per object rather than re-fetched for every triangle.
    std::unordered_map<int64_t, int> polymesh_vertex_index;
    std::map<uint, std::vector<vec3>> polymesh_vertices_cache;
    std::map<uint, std::vector<int3>> polymesh_faces_cache;
    std::map<uint, std::vector<vec3>> polymesh_normals_cache;

    // Per-vertex normals are written only when every vertex in the file has one, since the PLY header declares a single fixed property list for all vertices.
    std::vector<vec3> vertex_normals_out;
    bool all_vertices_have_normals = true;

    for (auto UUID: UUIDs) {
        const Primitive *prim_ptr = getPrimitivePointer_private(UUID);
        std::vector<vec3> vertices = prim_ptr->getVertices();
        PrimitiveType type = prim_ptr->getType();
        RGBcolor C = prim_ptr->getColor();
        C.scale(255.f);

        if (type == PRIMITIVE_TYPE_TRIANGLE) {
            bool wrote_shared_vertices = false;

            const uint parent_ObjID = prim_ptr->getParentObjectID();
            if (parent_ObjID != 0 && doesObjectExist(parent_ObjID) && getObjectType(parent_ObjID) == OBJECT_TYPE_POLYMESH) {
                const Polymesh *polymesh_ptr = getPolymeshObjectPointer_private(parent_ObjID);
                if (polymesh_ptr->getFaceCount() > 0) {
                    if (polymesh_faces_cache.find(parent_ObjID) == polymesh_faces_cache.end()) {
                        polymesh_faces_cache[parent_ObjID] = polymesh_ptr->getFaces();
                    }
                    if (polymesh_vertices_cache.find(parent_ObjID) == polymesh_vertices_cache.end()) {
                        polymesh_vertices_cache[parent_ObjID] = polymesh_ptr->getVertices();
                    }
                    const std::vector<int3> &mesh_faces = polymesh_faces_cache.at(parent_ObjID);
                    const std::vector<vec3> &mesh_vertices = polymesh_vertices_cache.at(parent_ObjID);
                    const int3 &mesh_face = mesh_faces.at(polymesh_ptr->getFaceIndexForPrimitive(UUID));
                    const int mesh_corner[3] = {mesh_face.x, mesh_face.y, mesh_face.z};

                    int written_index[3];
                    for (int i = 0; i < 3; i++) {
                        const int64_t key = (scast<int64_t>(parent_ObjID) << 32) | (scast<int64_t>(mesh_corner[i]) & 0xffffffffLL);
                        auto it = polymesh_vertex_index.find(key);
                        if (it != polymesh_vertex_index.end()) {
                            written_index[i] = it->second;
                        } else {
                            written_index[i] = scast<int>(vertex_count);
                            polymesh_vertex_index[key] = written_index[i];
                            verts.push_back(mesh_vertices.at(mesh_corner[i]));
                            // PLY stores one color per vertex, so a vertex shared between faces of differing color takes the color of the first face that writes it.
                            colors.push_back(C);
                            if (polymesh_ptr->hasVertexNormals()) {
                                if (polymesh_normals_cache.find(parent_ObjID) == polymesh_normals_cache.end()) {
                                    polymesh_normals_cache[parent_ObjID] = polymesh_ptr->getVertexNormals();
                                }
                                vertex_normals_out.push_back(polymesh_normals_cache.at(parent_ObjID).at(mesh_corner[i]));
                            } else {
                                all_vertices_have_normals = false;
                                vertex_normals_out.push_back(make_vec3(0, 0, 0));
                            }
                            vertex_count++;
                        }
                    }

                    faces.push_back(make_int3(written_index[0], written_index[1], written_index[2]));
                    wrote_shared_vertices = true;
                }
            }

            if (!wrote_shared_vertices) {
                faces.push_back(make_int3((int) vertex_count, (int) vertex_count + 1, (int) vertex_count + 2));
                for (int i = 0; i < 3; i++) {
                    verts.push_back(vertices.at(i));
                    colors.push_back(C);
                    all_vertices_have_normals = false;
                    vertex_normals_out.push_back(make_vec3(0, 0, 0));
                    vertex_count++;
                }
            }
        } else if (type == PRIMITIVE_TYPE_PATCH) {
            faces.push_back(make_int3((int) vertex_count, (int) vertex_count + 1, (int) vertex_count + 2));
            faces.push_back(make_int3((int) vertex_count, (int) vertex_count + 2, (int) vertex_count + 3));
            for (int i = 0; i < 4; i++) {
                verts.push_back(vertices.at(i));
                colors.push_back(C);
                all_vertices_have_normals = false;
                vertex_normals_out.push_back(make_vec3(0, 0, 0));
                vertex_count++;
            }
        }
    }

    const bool write_vertex_normals = all_vertices_have_normals && !verts.empty();

    PLYfile << "element vertex " << verts.size() << std::endl;
    PLYfile << "property float x" << std::endl << "property float y" << std::endl << "property float z" << std::endl;
    if (write_vertex_normals) {
        PLYfile << "property float nx" << std::endl << "property float ny" << std::endl << "property float nz" << std::endl;
    }
    PLYfile << "property uchar red" << std::endl << "property uchar green" << std::endl << "property uchar blue" << std::endl;
    PLYfile << "element face " << faces.size() << std::endl;
    PLYfile << "property list uchar int vertex_indices" << std::endl << "end_header" << std::endl;

    for (size_t v = 0; v < verts.size(); v++) {
        PLYfile << verts.at(v).x << " " << verts.at(v).y << " " << verts.at(v).z << " ";
        if (write_vertex_normals) {
            PLYfile << vertex_normals_out.at(v).x << " " << vertex_normals_out.at(v).y << " " << vertex_normals_out.at(v).z << " ";
        }
        PLYfile << round(colors.at(v).r) << " " << round(colors.at(v).g) << " " << round(colors.at(v).b) << std::endl;
    }

    for (auto &face: faces) {
        PLYfile << "3 " << face.x << " " << face.y << " " << face.z << std::endl;
    }

    PLYfile.close();
}

std::vector<uint> Context::loadOBJ(const char *filename, bool silent) {
    return loadOBJ(filename, nullorigin, 0, nullrotation, RGB::blue, "ZUP", silent);
}

std::vector<uint> Context::loadOBJ(const char *filename, const vec3 &origin, float height, const SphericalCoord &rotation, const RGBcolor &default_color, bool silent) {
    return loadOBJ(filename, origin, make_vec3(0, 0, height), rotation, default_color, "ZUP", silent);
}

std::vector<uint> Context::loadOBJ(const char *filename, const vec3 &origin, float height, const SphericalCoord &rotation, const RGBcolor &default_color, const char *upaxis, bool silent) {
    return loadOBJ(filename, origin, make_vec3(0, 0, height), rotation, default_color, upaxis, silent);
}

std::vector<uint> Context::loadOBJ(const char *filename, const vec3 &origin, const helios::vec3 &scale, const SphericalCoord &rotation, const RGBcolor &default_color, const char *upaxis, bool silent) {

    if (!silent) {
        std::cout << "Reading OBJ file " << filename << "..." << std::flush;
    }

    std::string fn = filename;
    std::string ext = getFileExtension(filename);
    if (ext != ".obj" && ext != ".OBJ") {
        helios_runtime_error("ERROR (Context::loadOBJ): File " + fn + " is not OBJ format.");
    }

    if (strcmp(upaxis, "XUP") != 0 && strcmp(upaxis, "YUP") != 0 && strcmp(upaxis, "ZUP") != 0) {
        helios_runtime_error("ERROR (Context::loadOBJ): Up axis of " + std::string(upaxis) + " is not valid.  Should be one of 'XUP', 'YUP', or 'ZUP'.");
    }

    std::string line, prop;

    std::vector<vec3> vertices;
    std::vector<vec2> texture_uv;
    std::vector<vec3> vertex_normals;
    std::map<std::string, std::vector<std::vector<int>>> face_inds, texture_inds, normal_inds;
    // The object/group label of each face, parallel to face_inds. Recorded per face (not per vertex) because OBJ grouping applies to elements: exporters commonly write every vertex
    // first and the 'g'/'o' statements only ahead of the faces, and vertices may be shared between groups.
    std::map<std::string, std::vector<std::string>> face_objects;

    std::map<std::string, OBJmaterial> materials;

    std::vector<uint> UUID;

    // Resolve file path using unified resolution
    std::filesystem::path resolved_path = resolveFilePath(filename);
    std::string resolved_filename = resolved_path.string();

    std::ifstream inputOBJ, inputMTL;
    inputOBJ.open(resolved_filename);

    if (!inputOBJ.is_open()) {
        helios_runtime_error("ERROR (Context::loadOBJ): Couldn't open " + std::string(filename));
    }

    // determine the base file path for resolved filename
    std::string filebase = getFilePath(resolved_filename);

    // determine bounding box
    float boxmin = 100000;
    float boxmax = -100000;

    std::string current_material = "none";
    std::string current_object = "none";
    std::string current_group = "none";

    size_t lineno = 0;
    while (inputOBJ.good()) {
        lineno++;

        inputOBJ >> line;

        // ------- COMMENTS --------- //
        if (line == "#") {
            getline(inputOBJ, line);

            // ------- MATERIAL LIBRARY ------- //
        } else if (line == "mtllib") {
            getline(inputOBJ, line);
            std::string material_file = trim_whitespace(line);
            materials = loadMTL(filebase, material_file, default_color);

            // ------- OBJECT ------- //
        } else if (line == "o") {
            getline(inputOBJ, line);
            current_object = trim_whitespace(line);
            if (current_object.empty()) {
                current_object = "none";
            }

            // ------- GROUP ------- //
            // Many exporters write 'g' rather than 'o'. A group name is used as the face's object label only when no 'o' name is in effect, so a file that has both keeps its 'o' names.
        } else if (line == "g") {
            getline(inputOBJ, line);
            current_group = trim_whitespace(line);
            if (current_group.empty()) {
                current_group = "none";
            }

            // ------- VERTICES --------- //
        } else if (line == "v") {
            getline(inputOBJ, line);
            // parse vertices into points
            vec3 verts(string2vec3(line.c_str()));
            vertices.emplace_back(verts);

            if (verts.z < boxmin) {
                boxmin = verts.z;
            }
            if (verts.z > boxmax) {
                boxmax = verts.z;
            }

            // ------- TEXTURE COORDINATES --------- //
        } else if (line == "vt") {
            getline(inputOBJ, line);
            line = trim_whitespace(line);
            // parse coordinates into uv
            vec2 uv(string2vec2(line.c_str()));
            texture_uv.emplace_back(uv);

            // ------- VERTEX NORMALS --------- //
        } else if (line == "vn") {
            getline(inputOBJ, line);
            line = trim_whitespace(line);
            vec3 normal(string2vec3(line.c_str()));
            vertex_normals.emplace_back(normal);

            // ------- MATERIALS --------- //
        } else if (line == "usemtl") {
            getline(inputOBJ, line);
            current_material = trim_whitespace(line);

            // ------- FACES --------- //
        } else if (line == "f") {
            getline(inputOBJ, line);
            // parse face vertices
            std::istringstream stream(line);
            std::string tmp;
            std::vector<int> f, u, n;
            while (stream.good()) {
                stream >> tmp;
                if (tmp.empty()) {
                    continue;
                }

                // A face vertex reference is one of 'v', 'v/vt', 'v//vn' or 'v/vt/vn'. Split on '/' so that an omitted middle field is preserved as an empty token rather than shifting the normal index into
                // the texture slot.
                std::string reference_fields[3];
                size_t field_index = 0;
                for (char character: tmp) {
                    if (character == '/') {
                        field_index++;
                        if (field_index > 2) {
                            helios_runtime_error("ERROR (Context::loadOBJ): Face vertex reference '" + tmp + "' on line " + std::to_string(lineno) +
                                                 " has more than three fields. Valid forms are v, v/vt, v//vn and v/vt/vn.");
                        }
                    } else {
                        reference_fields[field_index].push_back(character);
                    }
                }

                if (!reference_fields[0].empty()) {
                    int face;
                    if (!parse_int(reference_fields[0], face)) {
                        helios_runtime_error("ERROR (Context::loadOBJ): Face index on line " + std::to_string(lineno) + " must be an integer value.");
                    }
                    // A negative OBJ index is relative to the end of the element list declared so far.
                    if (face < 0) {
                        face = scast<int>(vertices.size()) + face + 1;
                    }
                    // Add bounds checking for face indices
                    if (face <= 0 || face > vertices.size()) {
                        helios_runtime_error("ERROR (Context::loadOBJ): Face vertex index " + std::to_string(face) + " on line " + std::to_string(lineno) + " is out of range. Valid range is 1-" + std::to_string(vertices.size()) +
                                             ". Check that vertex indices in face definitions reference existing vertices.");
                    }
                    f.push_back(face);
                }
                if (!reference_fields[1].empty()) {
                    int uv;
                    if (!parse_int(reference_fields[1], uv)) {
                        helios_runtime_error("ERROR (Context::loadOBJ): u,v index on line " + std::to_string(lineno) + " must be an integer value.");
                    }
                    if (uv < 0) {
                        uv = scast<int>(texture_uv.size()) + uv + 1;
                    }
                    // Add bounds checking for UV indices
                    if (uv <= 0 || uv > texture_uv.size()) {
                        helios_runtime_error("ERROR (Context::loadOBJ): Texture coordinate index " + std::to_string(uv) + " on line " + std::to_string(lineno) + " is out of range. Valid range is 1-" + std::to_string(texture_uv.size()) +
                                             ". Check that texture coordinate indices in face definitions reference existing texture coordinates.");
                    }
                    u.push_back(uv);
                }
                if (!reference_fields[2].empty()) {
                    int normal;
                    if (!parse_int(reference_fields[2], normal)) {
                        helios_runtime_error("ERROR (Context::loadOBJ): Vertex normal index on line " + std::to_string(lineno) + " must be an integer value.");
                    }
                    if (normal < 0) {
                        normal = scast<int>(vertex_normals.size()) + normal + 1;
                    }
                    // Add bounds checking for vertex normal indices
                    if (normal <= 0 || normal > vertex_normals.size()) {
                        helios_runtime_error("ERROR (Context::loadOBJ): Vertex normal index " + std::to_string(normal) + " on line " + std::to_string(lineno) + " is out of range. Valid range is 1-" +
                                             std::to_string(vertex_normals.size()) + ". Check that vertex normal indices in face definitions reference existing vertex normals.");
                    }
                    n.push_back(normal);
                }
            }
            face_inds[current_material].push_back(f);
            texture_inds[current_material].push_back(u);
            normal_inds[current_material].push_back(n);
            face_objects[current_material].push_back(current_object != "none" ? current_object : current_group);

            // ------ OTHER STUFF --------- //
        } else {
            getline(inputOBJ, line);
        }
    }

    vec3 scl = scale;
    if (scl.x == 0 && scl.y == 0 && scl.z > 0) {
        if (boxmax - boxmin > 1e-6f) {
            scl = make_vec3(scale.z / (boxmax - boxmin), scale.z / (boxmax - boxmin), scale.z / (boxmax - boxmin));
        } else {
            // Object is flat or has zero height - use uniform scaling of requested height
            scl = make_vec3(scale.z, scale.z, scale.z);
        }
    } else {
        if (scl.x == 0 && (scl.y != 0 || scl.z != 0)) {
            std::cout << "WARNING (Context::loadOBJ): Scaling factor given for x-direction is zero. Setting scaling factor to 1" << std::endl;
        }
        if (scl.y == 0 && (scl.x != 0 || scl.z != 0)) {
            std::cout << "WARNING (Context::loadOBJ): Scaling factor given for y-direction is zero. Setting scaling factor to 1" << std::endl;
        }
        if (scl.z == 0 && (scl.x != 0 || scl.y != 0)) {
            std::cout << "WARNING (Context::loadOBJ): Scaling factor given for z-direction is zero. Setting scaling factor to 1" << std::endl;
        }

        if (scl.x == 0) {
            scl.x = 1;
        }
        if (scl.y == 0) {
            scl.y = 1;
        }
        if (scl.z == 0) {
            scl.z = 1;
        }
    }

    // Structure to hold triangle data for parallel processing
    struct TriangleData {
        vec3 vert0, vert1, vert2;
        std::string texture;
        vec2 uv0, uv1, uv2;
        RGBcolor color;
        bool hasTexture;
        bool textureColorIsOverridden;
        std::string materialname;
        std::string object;
        // Indices (0-based) into the file's v and vn arrays for each of the three corners, so that the authored connectivity survives the fan triangulation and the silent dropping of degenerate triangles
        // below. int3(-1,-1,-1) means the file supplied no normals for this face.
        helios::int3 vertex_index;
        helios::int3 normal_index;
    };

    // Register all MTL materials in Context material system.
    // Material names from different OBJ files can collide (e.g., Blender's default "Material.001"),
    // so we generate unique names when a collision occurs and track the mapping.
    std::map<std::string, std::string> mtl_to_context_material;
    for (const auto &mat_entry : materials) {
        const std::string &matname = mat_entry.first;
        const OBJmaterial &mat = mat_entry.second;
        std::string context_matname = matname;
        if (doesMaterialExist(matname)) {
            int suffix = 1;
            do {
                context_matname = matname + "_" + std::to_string(suffix++);
            } while (doesMaterialExist(context_matname));
        }
        addMaterial(context_matname);
        setMaterialColor(context_matname, make_RGBAcolor(mat.color.r, mat.color.g, mat.color.b, 1));
        if (!mat.texture.empty()) {
            setMaterialTexture(context_matname, mat.texture);
        }
        setMaterialTextureColorOverride(context_matname, mat.textureColorIsOverridden);
        // The specular surface layer of the .mtl file's Ks, Ns and illum lines, which the visualizer shades and the radiation plug-in simulates
        if (mat.specular_n >= 0.f) {
            setMaterialData(context_matname, "specular_n", mat.specular_n);
        }
        if (mat.specular_roughness >= 0.f) {
            setMaterialData(context_matname, "specular_roughness", mat.specular_roughness);
        }
        if (mat.normal_map_kind != NORMAL_MAP_NONE) {
            if (mat.texture.empty()) {
                helios_runtime_error("ERROR (Context::loadOBJ): Material '" + matname + "' has the normal or bump map '" + mat.normal_map +
                                     "' but no diffuse texture (map_Kd). Helios gives triangles (u,v) coordinates only from a texture, and a normal map needs them; add a map_Kd image to the material.");
            }
            if (mat.normal_map_kind == NORMAL_MAP_TANGENT_SPACE) {
                setMaterialNormalMap(context_matname, mat.normal_map, mat.normal_map_strength);
            } else {
                setMaterialBumpMap(context_matname, mat.normal_map, mat.normal_map_strength);
            }
        }
        mtl_to_context_material[matname] = context_matname;
    }

    std::vector<TriangleData> triangleDataList;

    // First pass: Parallel data preparation - compute all triangle vertex data
    for (auto iter = face_inds.begin(); iter != face_inds.end(); ++iter) {
        std::string materialname = iter->first;

        std::string texture;
        RGBcolor color = default_color;
        bool textureColorIsOverridden = false;
        bool textureHasTransparency = false;

        if (materials.find(materialname) != materials.end()) {
            const OBJmaterial &mat = materials.at(materialname);

            texture = mat.texture;
            color = mat.color;
            textureColorIsOverridden = mat.textureColorIsOverridden;
            textureHasTransparency = mat.textureHasTransparency;
        }

        const auto &material_faces = face_inds.at(materialname);
        const auto &material_face_objects = face_objects.at(materialname);
        const auto &material_texture_inds = texture_inds.count(materialname) ? texture_inds.at(materialname) : std::vector<std::vector<int>>();
        const std::vector<std::vector<int>> empty_normal_inds;
        const auto &material_normal_inds = normal_inds.count(materialname) ? normal_inds.at(materialname) : empty_normal_inds;

        // Exception handling for OpenMP - capture exceptions and rethrow after parallel region
        std::string exception_message;
        bool exception_occurred = false;

        // Each face writes its triangles into its own bucket rather than into a shared list behind a
        // critical section. The old code took a lock once per *triangle*, which both serialized the
        // loop and made the returned UUID order depend on thread scheduling. Concatenating the
        // buckets in face order afterwards is lock-free and reproduces the serial ordering exactly,
        // so loadOBJ now returns the same UUIDs in the same order on every run regardless of thread
        // count - that determinism is the main reason for this structure.
        //
        // The wall-clock win is modest, because parsing the file dominates loadOBJ rather than this
        // loop: on an 18 MB / 146k-primitive OBJ (Windows, MSVC Release, 20 cores) the loop went
        // from 1.18 s at 20 threads and 1.14 s at 1 thread - i.e. slower with more threads - to
        // 1.08 s and 1.12 s respectively. The point is that added threads no longer make it worse.
        std::vector<std::vector<TriangleData>> face_triangles(material_faces.size());

#ifdef USE_OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
        for (int i = 0; i < static_cast<int>(material_faces.size()); i++) {
            try {
                for (uint t = 2; t < material_faces[i].size(); t++) {
                    vec3 v0 = vertices.at(material_faces[i][0] - 1);
                    vec3 v1 = vertices.at(material_faces[i][t - 1] - 1);
                    vec3 v2 = vertices.at(material_faces[i][t] - 1);

                    if ((v0 - v1).magnitude() == 0 || (v0 - v2).magnitude() == 0 || (v1 - v2).magnitude() == 0) {
                        continue;
                    }

                    if (strcmp(upaxis, "YUP") == 0) {
                        v0 = rotatePointAboutLine(v0, make_vec3(0, 0, 0), make_vec3(1, 0, 0), 0.5 * M_PI);
                        v1 = rotatePointAboutLine(v1, make_vec3(0, 0, 0), make_vec3(1, 0, 0), 0.5 * M_PI);
                        v2 = rotatePointAboutLine(v2, make_vec3(0, 0, 0), make_vec3(1, 0, 0), 0.5 * M_PI);
                    }

                    v0 = rotatePoint(v0, rotation);
                    v1 = rotatePoint(v1, rotation);
                    v2 = rotatePoint(v2, rotation);

                    // Calculate final triangle vertices after transformations
                    vec3 vert0 = origin + make_vec3(v0.x * scl.x, v0.y * scl.y, v0.z * scl.z);
                    vec3 vert1 = origin + make_vec3(v1.x * scl.x, v1.y * scl.y, v1.z * scl.z);
                    vec3 vert2 = origin + make_vec3(v2.x * scl.x, v2.y * scl.y, v2.z * scl.z);

                    // Check if triangle has sufficient area to avoid zero-area triangles
                    float triangle_area = calculateTriangleArea(vert0, vert1, vert2);

                    if (triangle_area > MIN_TRIANGLE_AREA_THRESHOLD) { // Only process triangle if area is not negligible
                        TriangleData triangleData;
                        triangleData.vert0 = vert0;
                        triangleData.vert1 = vert1;
                        triangleData.vert2 = vert2;
                        triangleData.texture = texture;
                        triangleData.color = color;
                        triangleData.textureColorIsOverridden = textureColorIsOverridden;
                        triangleData.materialname = mtl_to_context_material.count(materialname) ? mtl_to_context_material.at(materialname) : materialname;
                        triangleData.object = material_face_objects.at(i);

                        // Record which file vertices and normals this triangle came from. The fan uses corners 0, t-1 and t of the original face.
                        triangleData.vertex_index = make_int3(material_faces[i][0] - 1, material_faces[i][t - 1] - 1, material_faces[i][t] - 1);
                        if (i < material_normal_inds.size() && material_normal_inds[i].size() == material_faces[i].size()) {
                            triangleData.normal_index = make_int3(material_normal_inds[i][0] - 1, material_normal_inds[i][t - 1] - 1, material_normal_inds[i][t] - 1);
                        } else {
                            triangleData.normal_index = make_int3(-1, -1, -1);
                        }

                        // Handle texture coordinates if present
                        // First check if material has texture file
                        triangleData.hasTexture = !texture.empty();


                        // If texture exists, try to get UV coordinates
                        if (triangleData.hasTexture && i < material_texture_inds.size() && !material_texture_inds[i].empty() && t < material_texture_inds[i].size()) {

                            int iuv0 = material_texture_inds[i][0] - 1;
                            int iuv1 = material_texture_inds[i][t - 1] - 1;
                            int iuv2 = material_texture_inds[i][t] - 1;

                            if (iuv0 >= 0 && iuv0 < texture_uv.size() && iuv1 >= 0 && iuv1 < texture_uv.size() && iuv2 >= 0 && iuv2 < texture_uv.size()) {
                                triangleData.uv0 = texture_uv.at(iuv0);
                                triangleData.uv1 = texture_uv.at(iuv1);
                                triangleData.uv2 = texture_uv.at(iuv2);
                            } else {
                                helios_runtime_error("ERROR (Context::loadOBJ): Invalid texture coordinate indices in face for material '" + materialname + "'. " + "UV indices [" + std::to_string(iuv0 + 1) + ", " + std::to_string(iuv1 + 1) + ", " +
                                                     std::to_string(iuv2 + 1) + "] " + "exceed available UV coordinates (1-" + std::to_string(texture_uv.size()) + "). " +
                                                     "Check that all face texture coordinate references in the OBJ file are valid.");
                            }
                        } else if (triangleData.hasTexture) {
                            helios_runtime_error("ERROR (Context::loadOBJ): Material '" + materialname + "' specifies texture file '" + texture + "' " + "but face has no texture coordinates. Either remove the texture from the material " +
                                                 "or add texture coordinates (vt) and face texture indices (f v1/vt1 v2/vt2 v3/vt3) to the OBJ file.");
                        }

                        face_triangles[i].push_back(triangleData);
                    }
                }
            } catch (const std::exception &e) {
                // Capture exception in OpenMP-safe way
#ifdef USE_OPENMP
#pragma omp critical
#endif
                {
                    if (!exception_occurred) {
                        exception_message = e.what();
                        exception_occurred = true;
                    }
                }
            }
        }

        // Rethrow captured exception after parallel region
        if (exception_occurred) {
            helios_runtime_error(exception_message);
        }

        // Flatten the per-face buckets in face order (see note above the parallel loop).
        size_t triangle_count = 0;
        for (const auto &bucket: face_triangles) {
            triangle_count += bucket.size();
        }
        triangleDataList.reserve(triangleDataList.size() + triangle_count);
        for (auto &bucket: face_triangles) {
            triangleDataList.insert(triangleDataList.end(), std::make_move_iterator(bucket.begin()), std::make_move_iterator(bucket.end()));
        }
    }

    // Second pass: Sequential triangle creation to maintain thread safety
    for (const auto &triangleData: triangleDataList) {
        uint ID = 0;

        if (triangleData.hasTexture) {
            ID = addTriangle(triangleData.vert0, triangleData.vert1, triangleData.vert2, triangleData.texture.c_str(), triangleData.uv0, triangleData.uv1, triangleData.uv2);

            if (triangleData.textureColorIsOverridden) {
                setPrimitiveColor(ID, triangleData.color);
                overridePrimitiveTextureColor(ID);
            }
        } else {
            ID = addTriangle(triangleData.vert0, triangleData.vert1, triangleData.vert2, triangleData.color);
        }

        UUID.push_back(ID);

        if (!triangleData.materialname.empty() && doesMaterialExist(triangleData.materialname)) {
            assignMaterialToPrimitive(ID, triangleData.materialname);
        }

        if (triangleData.object != "none" && doesPrimitiveExist(ID)) {
            setPrimitiveData(ID, "object_label", triangleData.object);
        }
    }

    // Group the loaded triangles into a polymesh object so that the authored vertex-facet connectivity is retained rather than being flattened into a triangle soup. The vertices used here are the
    // already-transformed corners carried on each TriangleData, so the topology is built only from triangles that actually survived the degenerate-triangle filtering above.
    if (!UUID.empty()) {

        std::vector<vec3> mesh_vertices;
        std::vector<vec3> mesh_vertex_normals;
        std::vector<int3> mesh_faces;
        std::vector<uint> mesh_face_UUIDs;

        // Deduplicate by the source file's vertex index, which is what makes the mesh shared-vertex rather than a soup. A vertex referenced with differing normals across faces is split, since a single
        // vertex can only carry one normal in an indexed face set.
        // The (vertex index, normal index) pair is packed into a single 64-bit key so the dedup can use a hash map, which matters for meshes with millions of vertices.
        std::unordered_map<int64_t, int> source_index_to_mesh_index;
        const bool file_supplied_normals = !vertex_normals.empty();

        for (size_t t = 0; t < triangleDataList.size(); t++) {
            const TriangleData &triangleData = triangleDataList.at(t);
            const vec3 corner_vertices[3] = {triangleData.vert0, triangleData.vert1, triangleData.vert2};
            const int corner_vertex_index[3] = {triangleData.vertex_index.x, triangleData.vertex_index.y, triangleData.vertex_index.z};
            const int corner_normal_index[3] = {triangleData.normal_index.x, triangleData.normal_index.y, triangleData.normal_index.z};

            int face_corner[3];
            for (int c = 0; c < 3; c++) {
                const int64_t key = (scast<int64_t>(corner_vertex_index[c]) << 32) | (scast<int64_t>(corner_normal_index[c]) & 0xffffffffLL);
                auto it = source_index_to_mesh_index.find(key);
                if (it != source_index_to_mesh_index.end()) {
                    face_corner[c] = it->second;
                    continue;
                }

                face_corner[c] = scast<int>(mesh_vertices.size());
                source_index_to_mesh_index[key] = face_corner[c];
                mesh_vertices.push_back(corner_vertices[c]);

                if (file_supplied_normals) {
                    vec3 normal = make_vec3(0, 0, 1);
                    if (corner_normal_index[c] >= 0 && corner_normal_index[c] < scast<int>(vertex_normals.size())) {
                        normal = vertex_normals.at(corner_normal_index[c]);
                    }
                    // Apply the same orientation changes that were applied to the vertices. Translation does not affect a direction, and the scaling below is applied via the inverse-transpose so that a
                    // non-uniform scale does not tilt the normal off the surface.
                    if (strcmp(upaxis, "YUP") == 0) {
                        normal = rotatePointAboutLine(normal, make_vec3(0, 0, 0), make_vec3(1, 0, 0), 0.5 * M_PI);
                    }
                    normal = rotatePoint(normal, rotation);
                    normal = make_vec3(normal.x / scl.x, normal.y / scl.y, normal.z / scl.z);
                    const float magnitude = normal.magnitude();
                    if (magnitude > 0.f) {
                        normal = normal / magnitude;
                    }
                    mesh_vertex_normals.push_back(normal);
                }
            }

            mesh_faces.push_back(make_int3(face_corner[0], face_corner[1], face_corner[2]));
            mesh_face_UUIDs.push_back(UUID.at(t));
        }

        uint polymesh_ObjID = addPolymeshObject(UUID);
        getPolymeshObjectPointer_private(polymesh_ObjID)
                ->setTopology(mesh_vertices, mesh_faces, mesh_face_UUIDs, mesh_vertex_normals, {}, file_supplied_normals ? NORMAL_SOURCE_AUTHORED : NORMAL_SOURCE_NONE);

        // A file with no authored normals leaves the mesh shading flat, facet by facet, however the renderer
        // is configured. Generate normals from the connectivity that was just attached so that a curved
        // surface reads as curved; an exporter that omitted normals is far more often one that simply did not
        // write them than one asking for faceted shading. Normals that came from the file are left alone --
        // they are the author's intent and may encode shading the geometry alone does not imply.
        if (!file_supplied_normals) {
            computePolymeshObjectVertexNormals(polymesh_ObjID, default_import_crease_angle_degrees);
        }
    }

    if (!silent) {
        std::cout << "done." << std::endl;
    }

    return UUID;
}

namespace {

    // Conversions between the specular lines of a .mtl file and the specular surface layer of a material ("specular_roughness" and
    // "specular_n" material data, shared by the visualizer and the radiation plug-in). They follow Blender's OBJ exporter and
    // importer, the source of most .mtl files in use, so a material keeps its appearance in both directions:
    //  - "Ns" is (1 - r)^2 * 1000 for Blender's perceptual roughness r, whose GGX roughness is r^2.
    //  - "Ks" is Blender's specular level, a gray value with 0.5 meaning the reflectance at normal incidence of a dielectric of
    //    refractive index 1.5 (0.04); the reflectance is 0.08 times the level.

    //! Range of the GGX roughness of a surface layer, as the radiation plug-in and the visualizer accept it
    constexpr float min_specular_roughness = 0.05f;
    constexpr float max_specular_roughness = 1.f;
    //! Largest refractive index of a surface layer, as the radiation plug-in and the visualizer accept it
    constexpr float max_specular_refractive_index = 3.f;
    //! Reflectance at normal incidence per unit of the .mtl specular level ("Ks")
    constexpr float reflectance_per_mtl_specular_level = 0.08f;

    //! GGX roughness of the surface layer for an "Ns" value, clamped to the range a surface layer accepts
    float specularRoughnessFromMTL(float mtl_exponent) {
        const float perceptual_roughness = 1.f - std::sqrt(std::clamp(mtl_exponent, 0.f, 1000.f) / 1000.f);
        return std::clamp(perceptual_roughness * perceptual_roughness, min_specular_roughness, max_specular_roughness);
    }

    //! "Ns" value for the GGX roughness of a surface layer
    float specularRoughnessToMTL(float roughness) {
        const float smoothness = 1.f - std::sqrt(roughness);
        return smoothness * smoothness * 1000.f;
    }

    //! Refractive index of the surface layer for a "Ks" specular level, clamped to the range a surface layer accepts
    float specularRefractiveIndexFromMTL(float mtl_specular_level) {
        const float reflectance = std::clamp(reflectance_per_mtl_specular_level * mtl_specular_level, 0.f, 1.f);
        const float root = std::sqrt(reflectance);
        if (root >= 1.f) {
            return max_specular_refractive_index;
        }
        return std::clamp((1.f + root) / (1.f - root), 1.f, max_specular_refractive_index);
    }

    //! "Ks" specular level for the refractive index of a surface layer
    float specularRefractiveIndexToMTL(float refractive_index) {
        const float root = (refractive_index - 1.f) / (refractive_index + 1.f);
        return root * root / reflectance_per_mtl_specular_level;
    }

} // namespace

std::map<std::string, Context::OBJmaterial> Context::loadMTL(const std::string &filebase, const std::string &material_file, const RGBcolor &default_color) {
    std::ifstream inputMTL;

    std::string file = material_file;

    // For relative paths, resolve relative to the OBJ file's directory (filebase)
    // For absolute paths, use unified file resolution
    std::filesystem::path resolved_path;

    if (std::filesystem::path(file).is_absolute()) {
        // Absolute path - use unified resolution
        resolved_path = resolveFilePath(file);
    } else {
        // Relative path - resolve relative to OBJ file directory
        std::filesystem::path mtl_path = std::filesystem::path(filebase) / file;
        resolved_path = resolveFilePath(mtl_path.string());
    }

    std::string resolved_file = resolved_path.string();
    inputMTL.open(resolved_file.c_str());

    if (!inputMTL.is_open()) {
        helios_runtime_error("ERROR (Context::loadMTL): Could not open material file " + resolved_file + " after successful path resolution.");
    }

    std::map<std::string, OBJmaterial> materials;

    std::string line;

    inputMTL >> line;

    while (inputMTL.good()) {
        if (strcmp("#", line.c_str()) == 0) { // comments
            getline(inputMTL, line);
            inputMTL >> line;
        } else if (line == "newmtl") { // material library
            getline(inputMTL, line);
            std::string material_name = trim_whitespace(line);
            OBJmaterial mat(default_color, "", 0);
            materials.emplace(material_name, mat);

            std::string map_Kd, map_d;
            std::string norm_file, bump_file;
            float norm_strength = 1.f, bump_strength = 1.f;
            // Specular lines, negative where the material has none
            float specular_level = -1.f;
            float specular_exponent = -1.f;
            int illumination_model = -1;

            while (line != "newmtl" && inputMTL.good()) {
                inputMTL >> line;

                if (line == "newmtl") {
                    break;
                } else if (line == "norm" || line == "map_Bump" || line == "map_bump" || line == "bump") {
                    // "norm" names a tangent-space normal map; "map_Bump" and "bump" name a bump map, but many exporters write normal maps there too, so the image decides (see classifyBumpImage())
                    const bool is_norm = line == "norm";
                    getline(inputMTL, line);
                    std::istringstream stream(trim_whitespace(line));
                    std::vector<std::string> tokens;
                    std::string token;
                    while (stream >> token) {
                        tokens.push_back(token);
                    }
                    std::string map_file;
                    float strength = 1.f;
                    for (size_t t = 0; t < tokens.size(); t++) {
                        if (tokens[t] == "-bm" && t + 1 < tokens.size()) {
                            if (!parse_float(tokens[t + 1], strength)) {
                                helios_runtime_error("ERROR (Context::loadOBJ): The -bm option of the bump line of material '" + material_name + "' in " + resolved_file + " must be followed by a number.");
                            }
                            t++;
                            continue;
                        }
                        std::string ext = getFileExtension(tokens[t]);
                        std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return std::tolower(c); });
                        if (ext == ".png" || ext == ".jpg" || ext == ".jpeg") {
                            map_file = tokens[t];
                            if (!std::filesystem::exists(map_file)) {
                                map_file = (std::filesystem::path(filebase) / tokens[t]).string();
                                if (!std::filesystem::exists(map_file)) {
                                    helios_runtime_error("ERROR (Context::loadOBJ): Normal or bump map '" + tokens[t] + "' referenced by material '" + material_name + "' in " + resolved_file +
                                                         " cannot be found. Searched in current directory and OBJ file directory (" + filebase + ").");
                                }
                            }
                        }
                    }
                    if (map_file.empty()) {
                        // The image is the last item of the line, after any options
                        const std::string named = tokens.empty() ? std::string() : tokens.back();
                        helios_runtime_error("ERROR (Context::loadOBJ): The " + std::string(is_norm ? "norm" : "bump") + " line of material '" + material_name + "' in " + resolved_file +
                                             (named.empty() ? std::string(" names no image.") : " names '" + named + "', which is not a PNG or JPEG image (the only kinds Helios reads).") +
                                             " Convert the map to PNG, or remove the line to load the model without it.");
                    }
                    if (is_norm) {
                        norm_file = map_file;
                        norm_strength = strength;
                    } else {
                        bump_file = map_file;
                        bump_strength = strength;
                    }
                } else if (line == "Ks") {
                    // "Ks r [g b]": a gray value, or a color whose mean is taken, since the specular layer reflects every color alike
                    getline(inputMTL, line);
                    std::istringstream tokens(line);
                    std::string token;
                    std::vector<float> components;
                    while (tokens >> token) {
                        float component;
                        if (!parse_float(token, component) || component < 0.f) {
                            helios_runtime_error("ERROR (Context::loadOBJ): The Ks line of material '" + material_name + "' in " + resolved_file + " is 'Ks " + trim_whitespace(line) +
                                                 "', but Helios reads only one or three non-negative numbers there (a gray value or an RGB color). Correct the line, or remove it to load the material without a specular highlight setting.");
                        }
                        components.push_back(component);
                    }
                    if (components.size() != 1 && components.size() != 3) {
                        helios_runtime_error("ERROR (Context::loadOBJ): The Ks line of material '" + material_name + "' in " + resolved_file + " has " + std::to_string(components.size()) +
                                             " values, but it must have one (a gray value) or three (an RGB color).");
                    }
                    if (components.size() == 1) {
                        specular_level = components.front();
                    } else {
                        specular_level = (components.at(0) + components.at(1) + components.at(2)) / 3.f;
                    }
                } else if (line == "Ns") {
                    getline(inputMTL, line);
                    if (!parse_float(trim_whitespace(line), specular_exponent) || specular_exponent < 0.f) {
                        helios_runtime_error("ERROR (Context::loadOBJ): The Ns line of material '" + material_name + "' in " + resolved_file + " is 'Ns " + trim_whitespace(line) +
                                             "', but it must be a single non-negative number (the specular exponent).");
                    }
                } else if (line == "illum") {
                    getline(inputMTL, line);
                    if (!parse_int(trim_whitespace(line), illumination_model) || illumination_model < 0) {
                        helios_runtime_error("ERROR (Context::loadOBJ): The illum line of material '" + material_name + "' in " + resolved_file + " is 'illum " + trim_whitespace(line) +
                                             "', but it must be a single non-negative integer (the illumination model).");
                    }
                } else if (line == "map_a" || line == "map_Ka" || line == "Ka" || line == "map_Ks") {
                    getline(inputMTL, line);
                } else if (line == "map_Kd" || line == "map_d") {
                    std::string maptype = line;
                    getline(inputMTL, line);
                    line = trim_whitespace(line);
                    std::istringstream stream(line);
                    std::string tmp;
                    while (stream.good()) {
                        stream >> tmp;
                        std::string ext = getFileExtension(tmp);
                        if (ext == ".png" || ext == ".PNG" || ext == ".jpg" || ext == ".JPG" || ext == ".jpeg" || ext == ".JPEG") {
                            std::string texturefile = tmp;

                            // Check for texture file existence using filesystem operations (more efficient)
                            std::filesystem::path texture_path = texturefile;
                            bool texture_exists = false;

                            // First try the path as given in MTL file
                            if (std::filesystem::exists(texture_path)) {
                                texture_exists = true;
                            } else {
                                // Try looking in the same directory where OBJ file is located
                                texture_path = std::filesystem::path(filebase) / tmp;
                                texturefile = texture_path.string();
                                if (std::filesystem::exists(texture_path)) {
                                    texture_exists = true;
                                }
                            }

                            if (!texture_exists) {
                                helios_runtime_error("ERROR (Context::loadOBJ): Texture file '" + tmp + "' referenced in .mtl file cannot be found. " + "Searched in current directory and OBJ file directory (" + filebase + "). " +
                                                     "Ensure texture file exists or remove texture reference from material.");
                            }

                            if (maptype == "map_d") {
                                map_d = texturefile;
                            } else {
                                map_Kd = texturefile;
                            }
                        }
                    }
                } else if (line == "Kd") {
                    getline(inputMTL, line);
                    std::string color_str = trim_whitespace(line);
                    RGBAcolor color = string2RGBcolor(color_str.c_str());
                    materials.at(material_name).color = make_RGBcolor(color.r, color.g, color.b);
                } else {
                    getline(inputMTL, line);
                }
            }

            OBJmaterial &obj_material = materials.at(material_name);

            // Illumination models 0 and 1 have no specular highlight whatever Ks says; Blender writes 1 for a material whose specular level is 0
            if (illumination_model == 0 || illumination_model == 1) {
                obj_material.specular_n = 1.f;
            } else {
                if (specular_level >= 0.f) {
                    obj_material.specular_n = specularRefractiveIndexFromMTL(specular_level);
                }
                // A refractive index of 1 is no layer at all, which has no roughness
                if (specular_exponent >= 0.f && obj_material.specular_n != 1.f) {
                    obj_material.specular_roughness = specularRoughnessFromMTL(specular_exponent);
                }
            }

            if (!norm_file.empty()) {
                if (!bump_file.empty() && bump_file != norm_file) {
                    std::cerr << "WARNING (Context::loadOBJ): Material '" << material_name << "' in " << resolved_file << " names a normal map ('" << norm_file << "') and a bump map ('" << bump_file
                              << "'). Helios materials hold one of them, so the normal map is used and the bump map is ignored." << std::endl;
                }
                obj_material.normal_map = norm_file;
                obj_material.normal_map_kind = NORMAL_MAP_TANGENT_SPACE;
                obj_material.normal_map_strength = norm_strength;
            } else if (!bump_file.empty()) {
                obj_material.normal_map = bump_file;
                obj_material.normal_map_kind = classifyBumpImage(bump_file);
                obj_material.normal_map_strength = bump_strength;
            }

            if (!map_Kd.empty()) {
                materials.at(material_name).texture = map_Kd;
                if (!map_d.empty() && map_d != map_Kd) {
                    materials.at(material_name).textureHasTransparency = true;
                }
            } else if (!map_d.empty()) {
                materials.at(material_name).texture = map_d;
                materials.at(material_name).textureColorIsOverridden = true;
            }
        } else {
            getline(inputMTL, line);
            inputMTL >> line;
        }
    }

    return materials;
}

void Context::writeOBJ(const std::string &filename, bool write_normals, bool silent) const {
    writeOBJ(filename, getAllUUIDs(), {}, write_normals, silent);
}

void Context::writeOBJ(const std::string &filename, const std::vector<uint> &UUIDs, bool write_normals, bool silent) const {
    writeOBJ(filename, UUIDs, {}, write_normals, silent);
}

void Context::writeOBJ(const std::string &filename, const std::vector<uint> &UUIDs, const std::vector<std::string> &primitive_dat_fields, bool write_normals, bool silent) const {

    if (UUIDs.empty()) {
        std::cout << "WARNING (Context::writeOBJ): No primitives found to write - OBJ file " << filename << " will not be written." << std::endl;
        return;
    }
    if (filename.empty()) {
        std::cout << "WARNING (Context::writeOBJ): Filename was empty - OBJ file " << filename << " will not be written." << std::endl;
        return;
    }

    std::string objfilename = filename;
    std::string mtlfilename = filename;

    auto file_extension = getFileExtension(filename);
    auto file_stem = getFileStem(filename);
    auto file_path = getFilePath(filename);

    if (file_extension != ".obj" && file_extension != ".OBJ") { // append obj to file name
        objfilename.append(".obj");
        mtlfilename.append(".mtl");
    } else {
        if (!file_path.empty()) {
            std::filesystem::path mtl_path = std::filesystem::path(file_path) / (file_stem + ".mtl");
            mtlfilename = mtl_path.string();
        } else {
            mtlfilename = file_stem + ".mtl";
        }
    }

    if (!file_path.empty() && !std::filesystem::exists(file_path)) {
        std::error_code directory_error;
        std::filesystem::create_directories(file_path, directory_error);
        if (directory_error) {
            helios_runtime_error("ERROR (Context::writeOBJ): Output directory '" + file_path + "' does not exist and could not be created (" + directory_error.message() +
                                 "). Check that every component of the path that exists is a directory and that you have write permission.");
        }
    }

    if (!silent) {
        std::cout << "Writing OBJ file " << objfilename << "..." << std::flush;
    }

    std::vector<OBJmaterial> materials;
    std::unordered_map<std::string, uint> material_cache;
    // The decoded normals of each written material that has a normal or bump map, which are written as an image of their own
    std::map<uint, std::shared_ptr<const NormalMapTexels>> written_normal_maps;
    const size_t primitive_count = UUIDs.size();
    const size_t estimated_vertices = primitive_count * 4;

    std::vector<vec3> verts;
    verts.reserve(estimated_vertices);
    std::vector<vec3> normals;
    if (write_normals) {
        normals.reserve(primitive_count);
    }
    std::vector<vec2> uv;
    uv.reserve(estimated_vertices);

    std::map<uint, std::vector<int3>> faces;
    std::map<uint, std::vector<int3>> normal_inds;
    std::map<uint, std::vector<int3>> uv_inds;
    size_t vertex_count = 1;
    size_t normal_count = 0;
    size_t uv_count = 1;

    // UUID of the primitive that produced each face, stored alongside 'faces' and 'object_faces' so that the .dat rows can be written in the same order as the faces.
    const bool write_dat_files = !primitive_dat_fields.empty();
    std::map<uint, std::vector<uint>> face_UUIDs;
    std::map<std::string, std::map<uint, std::vector<uint>>> object_face_UUIDs;

    std::map<std::string, std::map<uint, std::vector<int3>>> object_faces;
    std::map<std::string, std::map<uint, std::vector<int3>>> object_normal_inds;
    std::map<std::string, std::map<uint, std::vector<int3>>> object_uv_inds;
    std::vector<std::string> object_order;
    object_order.reserve(primitive_count / 10);
    bool object_groups_found = false;

    // For a primitive belonging to a polymesh that carries an indexed face set, the mesh vertex index is written once and then referenced by every face that shares it, so that the shared-vertex topology
    // survives the write. Keyed by (object ID, mesh vertex index) -> 1-based index into the `verts` array being accumulated below.
    std::unordered_map<int64_t, int> polymesh_vertex_index;

    // The same sharing applied to the 'vn' records, so that a shared vertex contributes one normal rather than one per incident face.
    std::unordered_map<int64_t, int> polymesh_normal_index;

    // The mesh accessors below transform and return the whole vertex/normal array on every call, so the result is fetched once per polymesh object and reused for all of that object's primitives. Fetching
    // them inside the per-primitive loop would re-transform the entire mesh once per triangle, which is quadratic in the number of triangles.
    std::map<uint, std::vector<vec3>> polymesh_vertices_cache;
    std::map<uint, std::vector<vec3>> polymesh_normals_cache;
    std::map<uint, std::vector<int3>> polymesh_faces_cache;

    for (size_t p: UUIDs) {
        if (!doesPrimitiveExist(p)) {
            std::ostringstream err_stream;
            err_stream << "ERROR (Context::writeOBJ): Primitive with UUID " << p << " does not exist. "
                       << "Ensure all UUIDs in the input vector correspond to valid primitives before calling writeOBJ.";
            helios_runtime_error(err_stream.str());
        }

        const Primitive *prim_ptr = getPrimitivePointer_private(p);

        if (prim_ptr->getType() == PRIMITIVE_TYPE_VOXEL) {
            std::ostringstream err_stream;
            err_stream << "ERROR (Context::writeOBJ): Voxel primitives (UUID " << p << ") cannot be written to OBJ format. "
                       << "OBJ format only supports surface primitives (triangles, patches). "
                       << "Filter out voxel primitives before calling writeOBJ.";
            helios_runtime_error(err_stream.str());
        }

        std::vector<vec3> vertices = prim_ptr->getVertices();
        PrimitiveType type = prim_ptr->getType();
        RGBcolor C = prim_ptr->getColor();
        std::string texturefile = getPrimitiveColorTextureFile(p);
        bool texture_color_overridden = prim_ptr->isTextureColorOverridden();

        std::string obj_label = "default";
        if (doesPrimitiveDataExist(p, "object_label")) {
            getPrimitiveData(p, "object_label", obj_label);
            object_groups_found = true;
        }
        if (object_faces.find(obj_label) == object_faces.end()) {
            object_faces[obj_label] = {};
            object_normal_inds[obj_label] = {};
            object_uv_inds[obj_label] = {};
            object_order.push_back(obj_label);
        }

        const Material &primitive_material = this->materials.at(prim_ptr->materialID); // the local "materials" holds the .mtl entries
        std::string material_key = texturefile + "|" + std::to_string(C.r) + "," + std::to_string(C.g) + "," + std::to_string(C.b) + "|" + std::to_string(texture_color_overridden);
        // Materials whose maps decode to the same normals share one decode (see getMaterialNormalMapTexels()), which identifies them exactly
        std::shared_ptr<const NormalMapTexels> decoded_normal_map;
        if (primitive_material.normal_map_kind != NORMAL_MAP_NONE) {
            decoded_normal_map = getMaterialNormalMapTexels(prim_ptr->materialID);
            material_key += "|normal map " + std::to_string(reinterpret_cast<std::uintptr_t>(decoded_normal_map.get()));
        }
        // The specular surface layer, written as the Ks and Ns lines (negative where the material has none)
        float specular_roughness = -1.f;
        float specular_n = -1.f;
        if (primitive_material.doesMaterialDataExist("specular_roughness")) {
            primitive_material.getMaterialData("specular_roughness", specular_roughness);
        }
        if (primitive_material.doesMaterialDataExist("specular_n")) {
            primitive_material.getMaterialData("specular_n", specular_n);
        }
        if (specular_roughness >= 0.f || specular_n >= 0.f) {
            material_key += "|specular " + std::to_string(specular_roughness) + "," + std::to_string(specular_n);
        }

        uint material_ID;
        auto material_iter = material_cache.find(material_key);

        if (material_iter != material_cache.end()) {
            // Material exists in cache
            material_ID = material_iter->second;
        } else {
            // Create new material
            OBJmaterial mat(C, texturefile, materials.size());
            materials.emplace_back(mat);
            material_ID = mat.materialID;

            if (primitiveTextureHasTransparencyChannel(p)) {
                materials.back().textureHasTransparency = true;
            }
            if (texture_color_overridden) {
                materials.back().textureColorIsOverridden = true;
            }
            materials.back().specular_roughness = specular_roughness;
            materials.back().specular_n = specular_n;
            if (decoded_normal_map != nullptr) {
                // Written as the tangent-space normals Helios applies (strength, green-channel convention and the conversion of a bump map included), at a strength of 1
                materials.back().normal_map = primitive_material.normal_map_file;
                materials.back().normal_map_kind = NORMAL_MAP_TANGENT_SPACE;
                materials.back().normal_map_strength = 1.f;
                written_normal_maps[material_ID] = decoded_normal_map;
            }

            material_cache[material_key] = material_ID;
        }

        // Resolve the parent polymesh once per primitive: both the normal block below and the vertex block further down need it, and each resolution costs a map lookup plus a dynamic_cast.
        const uint parent_ObjID = prim_ptr->getParentObjectID();
        const Polymesh *polymesh_ptr = nullptr;
        if (type == PRIMITIVE_TYPE_TRIANGLE && parent_ObjID != 0 && doesObjectExist(parent_ObjID) && getObjectType(parent_ObjID) == OBJECT_TYPE_POLYMESH) {
            polymesh_ptr = getPolymeshObjectPointer_private(parent_ObjID);
        }

        // A primitive belonging to a polymesh that carries authored per-vertex normals is written with one normal per corner, so that a smooth mesh survives the round-trip. Everything else keeps the
        // historical behavior of a single flat normal per primitive.
        int3 primitive_normal_index = make_int3(-1, -1, -1);
        if (write_normals) {
            bool wrote_vertex_normals = false;

            {
                if (polymesh_ptr != nullptr && polymesh_ptr->hasVertexNormals() && polymesh_ptr->getFaceCount() > 0) {
                    if (polymesh_normals_cache.find(parent_ObjID) == polymesh_normals_cache.end()) {
                        polymesh_normals_cache[parent_ObjID] = polymesh_ptr->getVertexNormals();
                    }
                    if (polymesh_faces_cache.find(parent_ObjID) == polymesh_faces_cache.end()) {
                        polymesh_faces_cache[parent_ObjID] = polymesh_ptr->getFaces();
                    }
                    const std::vector<vec3> &mesh_normals = polymesh_normals_cache.at(parent_ObjID);
                    const std::vector<int3> &mesh_faces = polymesh_faces_cache.at(parent_ObjID);
                    const size_t face_index = polymesh_ptr->getFaceIndexForPrimitive(p);
                    const int3 &mesh_face = mesh_faces.at(face_index);
                    const int mesh_corner[3] = {mesh_face.x, mesh_face.y, mesh_face.z};

                    // Emit one normal per shared mesh vertex, matching how the vertices themselves are shared below, so that 'vn' records are not duplicated for a vertex used by several faces.
                    int written_normal_index[3];
                    for (int i = 0; i < 3; i++) {
                        const int64_t key = (scast<int64_t>(parent_ObjID) << 32) | (scast<int64_t>(mesh_corner[i]) & 0xffffffffLL);
                        auto it = polymesh_normal_index.find(key);
                        if (it != polymesh_normal_index.end()) {
                            written_normal_index[i] = it->second;
                        } else {
                            normal_count++;
                            written_normal_index[i] = scast<int>(normal_count);
                            polymesh_normal_index[key] = written_normal_index[i];
                            normals.push_back(mesh_normals.at(mesh_corner[i]));
                        }
                    }

                    primitive_normal_index = make_int3(written_normal_index[0], written_normal_index[1], written_normal_index[2]);
                    wrote_vertex_normals = true;
                }
            }

            if (!wrote_vertex_normals) {
                vec3 normal = getPrimitiveNormal(p);
                normals.push_back(normal);
                normal_count++;
                primitive_normal_index = make_int3(scast<int>(normal_count), scast<int>(normal_count), scast<int>(normal_count));
            }
        }

        if (type == PRIMITIVE_TYPE_TRIANGLE) {
            // A triangle belonging to a polymesh with retained connectivity is written against the mesh's shared vertices, so a vertex used by several faces is emitted once and referenced by index.
            // Everything else keeps the historical behavior of emitting three independent vertices per triangle.
            int3 ftmp;
            bool wrote_shared_vertices = false;

            {
                const uint vertex_parent_ObjID = parent_ObjID;
                const Polymesh *vertex_polymesh_ptr = polymesh_ptr;
                if (vertex_polymesh_ptr != nullptr && vertex_polymesh_ptr->getFaceCount() > 0) {
                    if (polymesh_faces_cache.find(vertex_parent_ObjID) == polymesh_faces_cache.end()) {
                        polymesh_faces_cache[vertex_parent_ObjID] = vertex_polymesh_ptr->getFaces();
                    }
                    if (polymesh_vertices_cache.find(vertex_parent_ObjID) == polymesh_vertices_cache.end()) {
                        polymesh_vertices_cache[vertex_parent_ObjID] = vertex_polymesh_ptr->getVertices();
                    }
                    const std::vector<int3> &mesh_faces = polymesh_faces_cache.at(vertex_parent_ObjID);
                    const std::vector<vec3> &mesh_vertices = polymesh_vertices_cache.at(vertex_parent_ObjID);
                    const size_t vertex_face_index = vertex_polymesh_ptr->getFaceIndexForPrimitive(p);
                    const int3 &mesh_face = mesh_faces.at(vertex_face_index);
                    const int mesh_corner[3] = {mesh_face.x, mesh_face.y, mesh_face.z};

                    int written_index[3];
                    for (int i = 0; i < 3; i++) {
                        const int64_t key = (scast<int64_t>(vertex_parent_ObjID) << 32) | (scast<int64_t>(mesh_corner[i]) & 0xffffffffLL);
                        auto it = polymesh_vertex_index.find(key);
                        if (it != polymesh_vertex_index.end()) {
                            written_index[i] = it->second;
                        } else {
                            written_index[i] = scast<int>(vertex_count);
                            polymesh_vertex_index[key] = written_index[i];
                            verts.push_back(mesh_vertices.at(mesh_corner[i]));
                            vertex_count++;
                        }
                    }

                    ftmp = make_int3(written_index[0], written_index[1], written_index[2]);
                    wrote_shared_vertices = true;
                }
            }

            if (!wrote_shared_vertices) {
                ftmp = make_int3((int) vertex_count, (int) vertex_count + 1, (int) vertex_count + 2);
                for (int i = 0; i < 3; i++) {
                    verts.push_back(vertices.at(i));
                    vertex_count++;
                }
            }

            faces[material_ID].push_back(ftmp);
            object_faces[obj_label][material_ID].push_back(ftmp);
            if (write_dat_files) {
                face_UUIDs[material_ID].push_back(p);
                object_face_UUIDs[obj_label][material_ID].push_back(p);
            }

            if (write_normals) {
                normal_inds[material_ID].push_back(primitive_normal_index);
                object_normal_inds[obj_label][material_ID].push_back(primitive_normal_index);
            }

            std::vector<vec2> uv_v = getTrianglePointer_private(p)->getTextureUV();
            if (getTrianglePointer_private(p)->hasTexture()) {
                int3 tuv = make_int3((int) uv_count, (int) uv_count + 1, (int) uv_count + 2);
                uv_inds[material_ID].push_back(tuv);
                object_uv_inds[obj_label][material_ID].push_back(tuv);
                for (int i = 0; i < 3; i++) {
                    uv.push_back(uv_v.at(i));
                    uv_count++;
                }
            } else {
                int3 tuv = make_int3(-1, -1, -1);
                uv_inds[material_ID].push_back(tuv);
                object_uv_inds[obj_label][material_ID].push_back(tuv);
            }
        } else if (type == PRIMITIVE_TYPE_PATCH) {
            int3 ftmp1 = make_int3((int) vertex_count, (int) vertex_count + 1, (int) vertex_count + 2);
            int3 ftmp2 = make_int3((int) vertex_count, (int) vertex_count + 2, (int) vertex_count + 3);
            faces[material_ID].push_back(ftmp1);
            faces[material_ID].push_back(ftmp2);
            object_faces[obj_label][material_ID].push_back(ftmp1);
            object_faces[obj_label][material_ID].push_back(ftmp2);
            if (write_dat_files) {
                face_UUIDs[material_ID].insert(face_UUIDs[material_ID].end(), 2, scast<uint>(p));
                object_face_UUIDs[obj_label][material_ID].insert(object_face_UUIDs[obj_label][material_ID].end(), 2, scast<uint>(p));
            }
            for (int i = 0; i < 4; i++) {
                verts.push_back(vertices.at(i));
                vertex_count++;
            }
            std::vector<vec2> uv_v;
            uv_v = getPatchPointer_private(p)->getTextureUV();

            if (write_normals) {
                normal_inds[material_ID].push_back(primitive_normal_index);
                normal_inds[material_ID].push_back(primitive_normal_index);
                object_normal_inds[obj_label][material_ID].push_back(primitive_normal_index);
                object_normal_inds[obj_label][material_ID].push_back(primitive_normal_index);
            }

            if (getPatchPointer_private(p)->hasTexture()) {
                int3 tuv1 = make_int3((int) uv_count, (int) uv_count + 1, (int) uv_count + 2);
                int3 tuv2 = make_int3((int) uv_count, (int) uv_count + 2, (int) uv_count + 3);
                uv_inds[material_ID].push_back(tuv1);
                uv_inds[material_ID].push_back(tuv2);
                object_uv_inds[obj_label][material_ID].push_back(tuv1);
                object_uv_inds[obj_label][material_ID].push_back(tuv2);
                if (uv_v.empty()) { // default (u,v)
                    uv.push_back(make_vec2(0, 1));
                    uv.push_back(make_vec2(1, 1));
                    uv.push_back(make_vec2(1, 0));
                    uv.push_back(make_vec2(0, 0));
                    uv_count += 4;
                } else { // custom (u,v)
                    for (int i = 0; i < 4; i++) {
                        uv.push_back(uv_v.at(i));
                        uv_count++;
                    }
                }
            } else {
                int3 tuv = make_int3(-1, -1, -1);
                uv_inds[material_ID].push_back(tuv);
                uv_inds[material_ID].push_back(tuv);
                object_uv_inds[obj_label][material_ID].push_back(tuv);
                object_uv_inds[obj_label][material_ID].push_back(tuv);
            }
        }
    }

    // Every requested label must be writable for every primitive before any file is touched, so that a bad request never leaves a partial or zero-filled .dat file behind.
    for (const std::string &label: primitive_dat_fields) {
        for (uint UUID: UUIDs) {
            if (!doesPrimitiveDataExist(UUID, label.c_str())) {
                helios_runtime_error("ERROR (Context::writeOBJ): Primitive data '" + label + "' does not exist for primitive UUID " + std::to_string(UUID) +
                                     ", so its .dat file cannot be written. Set this data on every primitive being written, or remove '" + label + "' from the primitive_dat_fields argument.");
            }
        }
        // The Context registers a single type per primitive data label, so one check covers every primitive.
        const HeliosDataType data_type = getPrimitiveDataType(label.c_str());
        if (data_type != HELIOS_TYPE_INT && data_type != HELIOS_TYPE_UINT && data_type != HELIOS_TYPE_FLOAT && data_type != HELIOS_TYPE_DOUBLE && data_type != HELIOS_TYPE_STRING) {
            helios_runtime_error("ERROR (Context::writeOBJ): Primitive data '" + label + "' (e.g., for primitive UUID " + std::to_string(UUIDs.front()) + ") has type '" + dataTypeToString(data_type) +
                                 "', which cannot be written to a .dat file. Only scalar primitive data (int, uint, float, double, or string) is supported.");
        }
    }

    if (write_normals)
        assert(normal_inds.size() == faces.size());
    //  assert(verts.size() == faces.size());
    assert(uv_inds.size() == faces.size());
    for (int i = 0; i < faces.size(); i++) {
        assert(uv_inds.at(i).size() == faces.at(i).size());
    }

    // copy material textures to new directory and edit old file paths
    std::filesystem::path output_path = std::filesystem::path(file_path);
    std::filesystem::path texture_dir = output_path.parent_path();

    // If no parent path (filename only), use current directory
    if (texture_dir.empty()) {
        texture_dir = ".";
    }

    // Copies an image next to the output file and returns the name to write in the .mtl file, or the original path if it cannot be copied
    auto copyImageToOutputDirectory = [&texture_dir](const std::string &image) -> std::string {
        std::error_code ec;
        std::filesystem::path source_path = std::filesystem::absolute(image, ec);

        // If we can't resolve the absolute path, try the original path
        if (ec) {
            source_path = std::filesystem::path(image);
        }

        if (!std::filesystem::exists(source_path)) {
            // Skip missing image files silently (maintain original behavior)
            return image;
        }

        auto filename = source_path.filename();
        std::filesystem::path dest_path = texture_dir / filename;

        // Skip copying if source and destination are the same file
        bool same_file = false;
        try {
            same_file = std::filesystem::equivalent(source_path, dest_path, ec);
            if (ec)
                same_file = false; // If we can't determine equivalence, assume different
        } catch (...) {
            same_file = false;
        }

        if (same_file) {
            return filename.string();
        }

        // Attempt to copy file, but don't fail if it doesn't work
        try {
            std::filesystem::copy_file(source_path, dest_path, std::filesystem::copy_options::overwrite_existing, ec);
            if (!ec) {
                return filename.string();
            } // else keep original path
        } catch (...) {
            // If copy fails for any reason, keep original path
            // This maintains backward compatibility
        }
        return image;
    };

    for (auto &material: materials) {
        if (!material.texture.empty()) {
            material.texture = copyImageToOutputDirectory(material.texture);
        }
        const auto decoded = written_normal_maps.find(material.materialID);
        if (decoded != written_normal_maps.end() && !material.texture.empty()) {
            // The decoded normals, under a name of the written model's own, so that no image of the same name (a texture, or another map) is overwritten
            const NormalMapTexels &texels = *decoded->second;
            std::vector<RGBAcolor> pixels(size_t(texels.resolution.x) * size_t(texels.resolution.y));
            for (int row = 0; row < texels.resolution.y; row++) {
                for (int column = 0; column < texels.resolution.x; column++) {
                    const vec3 normal = texels.getNormal(column, row);
                    pixels[size_t(row) * size_t(texels.resolution.x) + size_t(column)] = make_RGBAcolor(0.5f * normal.x + 0.5f, 0.5f * normal.y + 0.5f, 0.5f * normal.z + 0.5f, 1.f);
                }
            }
            const std::string normal_map_name = file_stem + "_normal_" + std::to_string(material.materialID) + ".png";
            writePNG((texture_dir / normal_map_name).string(), uint(texels.resolution.x), uint(texels.resolution.y), pixels);
            material.normal_map = normal_map_name;
        }
    }

    std::ofstream objfstream;
    objfstream.open(objfilename);
    if (!objfstream.is_open()) {
        helios_runtime_error("ERROR (Context::writeOBJ): Could not open file '" + objfilename + "' for writing. Check that the directory exists and that you have write permission.");
    }
    std::ofstream mtlfstream;
    mtlfstream.open(mtlfilename);
    if (!mtlfstream.is_open()) {
        helios_runtime_error("ERROR (Context::writeOBJ): Could not open file '" + mtlfilename + "' for writing. Check that the directory exists and that you have write permission.");
    }

    objfstream << "# Helios auto-generated OBJ File" << std::endl;
    objfstream << "# baileylab.ucdavis.edu/software/helios" << std::endl;
    objfstream << "mtllib " << getFileName(mtlfilename) << std::endl;

    // Parallel string formatting for vertices, normals, and UV coordinates
    std::vector<std::string> vertex_chunks;
    const int num_threads = std::min(static_cast<int>(verts.size() / 1000 + 1), std::max(1, static_cast<int>(std::thread::hardware_concurrency())));
    vertex_chunks.resize(num_threads);

#ifdef USE_OPENMP
#pragma omp parallel num_threads(num_threads)
#endif
    {
        // Chunk by the team size actually granted: the runtime may form a smaller team than requested (e.g., inside an enclosing parallel region), and chunks for threads that never start would be lost.
        int tid = 0;
        int team_size = 1;
#ifdef USE_OPENMP
        tid = omp_get_thread_num();
        team_size = omp_get_num_threads();
#endif
        std::ostringstream vertex_stream;
        vertex_stream.precision(8);

        const size_t chunk_size = (verts.size() + team_size - 1) / team_size;
        const size_t start_idx = tid * chunk_size;
        const size_t end_idx = std::min(start_idx + chunk_size, verts.size());

        for (size_t i = start_idx; i < end_idx; i++) {
            vertex_stream << "v " << verts[i].x << " " << verts[i].y << " " << verts[i].z << "\n";
        }

        vertex_chunks[tid] = vertex_stream.str();
    }

    for (const auto &chunk: vertex_chunks) {
        objfstream << chunk;
    }

    if (write_normals) {
        std::vector<std::string> normal_chunks;
        normal_chunks.resize(num_threads);

#ifdef USE_OPENMP
#pragma omp parallel num_threads(num_threads)
#endif
        {
            int tid = 0;
            int team_size = 1;
#ifdef USE_OPENMP
            tid = omp_get_thread_num();
            team_size = omp_get_num_threads();
#endif
            std::ostringstream normal_stream;
            normal_stream.precision(8);

            const size_t chunk_size = (normals.size() + team_size - 1) / team_size;
            const size_t start_idx = tid * chunk_size;
            const size_t end_idx = std::min(start_idx + chunk_size, normals.size());

            const float epsilon = 1e-7;
            for (size_t i = start_idx; i < end_idx; i++) {
                vec3 n = normals[i];
                if (std::abs(n.x) < epsilon)
                    n.x = 0;
                if (std::abs(n.y) < epsilon)
                    n.y = 0;
                if (std::abs(n.z) < epsilon)
                    n.z = 0;
                normal_stream << "vn " << n.x << " " << n.y << " " << n.z << "\n";
            }

            normal_chunks[tid] = normal_stream.str();
        }

        for (const auto &chunk: normal_chunks) {
            objfstream << chunk;
        }
    }

    if (!uv.empty()) {
        std::vector<std::string> uv_chunks;
        uv_chunks.resize(num_threads);

#ifdef USE_OPENMP
#pragma omp parallel num_threads(num_threads)
#endif
        {
            int tid = 0;
            int team_size = 1;
#ifdef USE_OPENMP
            tid = omp_get_thread_num();
            team_size = omp_get_num_threads();
#endif
            std::ostringstream uv_stream;
            uv_stream.precision(8);

            const size_t chunk_size = (uv.size() + team_size - 1) / team_size;
            const size_t start_idx = tid * chunk_size;
            const size_t end_idx = std::min(start_idx + chunk_size, uv.size());

            for (size_t i = start_idx; i < end_idx; i++) {
                uv_stream << "vt " << uv[i].x << " " << uv[i].y << "\n";
            }

            uv_chunks[tid] = uv_stream.str();
        }

        for (const auto &chunk: uv_chunks) {
            objfstream << chunk;
        }
    }

    // UUID of the primitive behind each face, in the order the faces are written to the OBJ; row i of each .dat file corresponds to entry i.
    std::vector<uint> dat_row_UUIDs;
    if (write_dat_files) {
        dat_row_UUIDs.reserve(primitive_count * 2);
    }

    // Parallel face string generation

    if (object_groups_found) {
        // Process object groups sequentially (maintain OBJ structure)
        // but parallelize face generation within each material group
        for (const auto &obj_label: object_order) {
            objfstream << "o " << obj_label << "\n";

            for (int mat = 0; mat < materials.size(); mat++) {
                auto fit = object_faces[obj_label].find(mat);
                if (fit == object_faces[obj_label].end())
                    continue;

                objfstream << "usemtl material" << mat << "\n";

                const auto &current_faces = fit->second;
                if (write_dat_files) {
                    const std::vector<uint> &group_face_UUIDs = object_face_UUIDs.at(obj_label).at(mat);
                    dat_row_UUIDs.insert(dat_row_UUIDs.end(), group_face_UUIDs.begin(), group_face_UUIDs.end());
                }
                if (current_faces.size() > 100) { // Only parallelize if enough faces
                    // Parallel face string generation for this material
                    std::vector<std::string> face_chunks;
                    face_chunks.resize(num_threads);

#ifdef USE_OPENMP
#pragma omp parallel num_threads(num_threads)
#endif
                    {
                        int tid = 0;
                        int team_size = 1;
#ifdef USE_OPENMP
                        tid = omp_get_thread_num();
                        team_size = omp_get_num_threads();
#endif
                        std::ostringstream face_stream;

                        const size_t chunk_size = (current_faces.size() + team_size - 1) / team_size;
                        const size_t start_idx = tid * chunk_size;
                        const size_t end_idx = std::min(start_idx + chunk_size, current_faces.size());

                        for (size_t f = start_idx; f < end_idx; f++) {
                            if (uv.empty()) {
                                if (write_normals) {
                                    face_stream << "f " << current_faces[f].x << "//" << object_normal_inds[obj_label][mat][f].x << " " << current_faces[f].y << "//" << object_normal_inds[obj_label][mat][f].y << " " << current_faces[f].z
                                                << "//" << object_normal_inds[obj_label][mat][f].z << "\n";
                                } else {
                                    face_stream << "f " << current_faces[f].x << " " << current_faces[f].y << " " << current_faces[f].z << "\n";
                                }
                            } else if (object_uv_inds[obj_label][mat][f].x < 0) {
                                face_stream << "f " << current_faces[f].x << "/1 " << current_faces[f].y << "/1 " << current_faces[f].z << "/1\n";
                            } else {
                                if (write_normals) {
                                    face_stream << "f " << current_faces[f].x << "/" << object_uv_inds[obj_label][mat][f].x << "/" << object_normal_inds[obj_label][mat][f].x << " " << current_faces[f].y << "/"
                                                << object_uv_inds[obj_label][mat][f].y << "/" << object_normal_inds[obj_label][mat][f].y << " " << current_faces[f].z << "/" << object_uv_inds[obj_label][mat][f].z << "/"
                                                << object_normal_inds[obj_label][mat][f].z << "\n";
                                } else {
                                    face_stream << "f " << current_faces[f].x << "/" << object_uv_inds[obj_label][mat][f].x << " " << current_faces[f].y << "/" << object_uv_inds[obj_label][mat][f].y << " " << current_faces[f].z << "/"
                                                << object_uv_inds[obj_label][mat][f].z << "\n";
                                }
                            }
                        }

                        face_chunks[tid] = face_stream.str();
                    }

                    // Sequential write of face chunks
                    for (const auto &chunk: face_chunks) {
                        objfstream << chunk;
                    }
                } else {
                    // For small face counts, use original sequential approach
                    for (size_t f = 0; f < current_faces.size(); ++f) {
                        if (uv.empty()) {
                            if (write_normals) {
                                objfstream << "f " << current_faces[f].x << "//" << object_normal_inds[obj_label][mat][f].x << " " << current_faces[f].y << "//" << object_normal_inds[obj_label][mat][f].y << " " << current_faces[f].z
                                           << "//" << object_normal_inds[obj_label][mat][f].z << std::endl;
                            } else {
                                objfstream << "f " << current_faces[f].x << " " << current_faces[f].y << " " << current_faces[f].z << std::endl;
                            }
                        } else if (object_uv_inds[obj_label][mat][f].x < 0) {
                            objfstream << "f " << current_faces[f].x << "/1 " << current_faces[f].y << "/1 " << current_faces[f].z << "/1" << std::endl;
                        } else {
                            if (write_normals) {
                                objfstream << "f " << current_faces[f].x << "/" << object_uv_inds[obj_label][mat][f].x << "/" << object_normal_inds[obj_label][mat][f].x << " " << current_faces[f].y << "/"
                                           << object_uv_inds[obj_label][mat][f].y << "/" << object_normal_inds[obj_label][mat][f].y << " " << current_faces[f].z << "/" << object_uv_inds[obj_label][mat][f].z << "/"
                                           << object_normal_inds[obj_label][mat][f].z << std::endl;
                            } else {
                                objfstream << "f " << current_faces[f].x << "/" << object_uv_inds[obj_label][mat][f].x << " " << current_faces[f].y << "/" << object_uv_inds[obj_label][mat][f].y << " " << current_faces[f].z << "/"
                                           << object_uv_inds[obj_label][mat][f].z << std::endl;
                            }
                        }
                    }
                }
            }
        }
    } else {
        // No object groups - simpler structure, better parallelization opportunity
        for (int mat = 0; mat < materials.size(); mat++) {
            assert(materials.at(mat).materialID == mat);
            objfstream << "usemtl material" << mat << "\n";

            const auto &current_faces = faces.at(mat);
            if (write_dat_files) {
                const std::vector<uint> &material_face_UUIDs = face_UUIDs.at(mat);
                dat_row_UUIDs.insert(dat_row_UUIDs.end(), material_face_UUIDs.begin(), material_face_UUIDs.end());
            }
            if (current_faces.size() > 100) { // Only parallelize if enough faces
                // Parallel face string generation for this material
                std::vector<std::string> face_chunks;
                face_chunks.resize(num_threads);

#ifdef USE_OPENMP
#pragma omp parallel num_threads(num_threads)
#endif
                {
                    int tid = 0;
                    int team_size = 1;
#ifdef USE_OPENMP
                    tid = omp_get_thread_num();
                    team_size = omp_get_num_threads();
#endif
                    std::ostringstream face_stream;

                    const size_t chunk_size = (current_faces.size() + team_size - 1) / team_size;
                    const size_t start_idx = tid * chunk_size;
                    const size_t end_idx = std::min(start_idx + chunk_size, current_faces.size());

                    for (size_t f = start_idx; f < end_idx; f++) {
                        if (uv.empty()) {
                            if (write_normals) {
                                face_stream << "f " << current_faces[f].x << "//" << normal_inds.at(mat)[f].x << " " << current_faces[f].y << "//" << normal_inds.at(mat)[f].y << " " << current_faces[f].z << "//" << normal_inds.at(mat)[f].z << "\n";
                            } else {
                                face_stream << "f " << current_faces[f].x << " " << current_faces[f].y << " " << current_faces[f].z << "\n";
                            }
                        } else if (uv_inds.at(mat)[f].x < 0) {
                            face_stream << "f " << current_faces[f].x << "/1 " << current_faces[f].y << "/1 " << current_faces[f].z << "/1\n";
                        } else {
                            if (write_normals) {
                                face_stream << "f " << current_faces[f].x << "/" << uv_inds.at(mat)[f].x << "/" << normal_inds.at(mat)[f].x << " " << current_faces[f].y << "/" << uv_inds.at(mat)[f].y << "/" << normal_inds.at(mat)[f].y
                                            << " " << current_faces[f].z << "/" << uv_inds.at(mat)[f].z << "/" << normal_inds.at(mat)[f].z << "\n";
                            } else {
                                face_stream << "f " << current_faces[f].x << "/" << uv_inds.at(mat)[f].x << " " << current_faces[f].y << "/" << uv_inds.at(mat)[f].y << " " << current_faces[f].z << "/" << uv_inds.at(mat)[f].z << "\n";
                            }
                        }
                    }

                    face_chunks[tid] = face_stream.str();
                }

                // Sequential write of face chunks
                for (const auto &chunk: face_chunks) {
                    objfstream << chunk;
                }
            } else {
                // For small face counts, use original sequential approach
                for (int f = 0; f < current_faces.size(); f++) {
                    if (uv.empty()) {
                        if (write_normals) {
                            objfstream << "f " << current_faces[f].x << "//" << normal_inds.at(mat)[f].x << " " << current_faces[f].y << "//" << normal_inds.at(mat)[f].y << " " << current_faces[f].z << "//" << normal_inds.at(mat)[f].z << std::endl;
                        } else {
                            objfstream << "f " << current_faces[f].x << " " << current_faces[f].y << " " << current_faces[f].z << std::endl;
                        }
                    } else if (uv_inds.at(mat)[f].x < 0) {
                        objfstream << "f " << current_faces[f].x << "/1 " << current_faces[f].y << "/1 " << current_faces[f].z << "/1" << std::endl;
                    } else {
                        if (write_normals) {
                            objfstream << "f " << current_faces[f].x << "/" << uv_inds.at(mat)[f].x << "/" << normal_inds.at(mat)[f].x << " " << current_faces[f].y << "/" << uv_inds.at(mat)[f].y << "/" << normal_inds.at(mat)[f].y
                                       << " " << current_faces[f].z << "/" << uv_inds.at(mat)[f].z << "/" << normal_inds.at(mat)[f].z << std::endl;
                        } else {
                            objfstream << "f " << current_faces[f].x << "/" << uv_inds.at(mat)[f].x << " " << current_faces[f].y << "/" << uv_inds.at(mat)[f].y << " " << current_faces[f].z << "/" << uv_inds.at(mat)[f].z << std::endl;
                        }
                    }
                }
            }
        }
    }

    for (int mat = 0; mat < materials.size(); mat++) {
        if (materials.at(mat).texture.empty()) {
            RGBcolor current_color = materials.at(mat).color;
            mtlfstream << "newmtl material" << mat << std::endl;
            mtlfstream << "Ka " << current_color.r << " " << current_color.g << " " << current_color.b << std::endl;
            mtlfstream << "Kd " << current_color.r << " " << current_color.g << " " << current_color.b << std::endl;
            mtlfstream << "illum 2 " << std::endl;
        } else {
            std::string current_texture = materials.at(mat).texture;
            mtlfstream << "newmtl material" << mat << std::endl;
            if (materials.at(mat).textureColorIsOverridden) {
                RGBcolor current_color = materials.at(mat).color;
                mtlfstream << "Ka " << current_color.r << " " << current_color.g << " " << current_color.b << std::endl;
                mtlfstream << "Kd " << current_color.r << " " << current_color.g << " " << current_color.b << std::endl;
            } else {
                mtlfstream << "map_Kd " << current_texture << std::endl;
            }
            // A normal map needs the texture's (u,v) coordinates when the file is read back, so an overridden texture is still named (as the transparency map, which loadOBJ() reads as an overridden texture)
            if (materials.at(mat).textureHasTransparency || (materials.at(mat).textureColorIsOverridden && materials.at(mat).normal_map_kind != NORMAL_MAP_NONE)) {
                mtlfstream << "map_d " << current_texture << std::endl;
            }
            mtlfstream << "illum 2 " << std::endl;
        }
        const OBJmaterial &written = materials.at(mat);
        // A material without a specular surface layer gets no Ks or Ns line, so that a program reading the file back (Helios included) gives it its own default highlight
        if (written.specular_n >= 0.f) {
            const float specular_level = specularRefractiveIndexToMTL(written.specular_n);
            mtlfstream << "Ks " << specular_level << " " << specular_level << " " << specular_level << std::endl;
        }
        if (written.specular_roughness >= 0.f) {
            mtlfstream << "Ns " << specularRoughnessToMTL(written.specular_roughness) << std::endl;
        }
        if (written.normal_map_kind != NORMAL_MAP_NONE && written.texture.empty()) {
            // Without a texture the faces are written without (u,v) coordinates, on which the map could not be placed when the file is read back
            std::cerr << "WARNING (Context::writeOBJ): Primitives with the normal or bump map '" << written.normal_map << "' have no texture, so their faces are written without (u,v) coordinates and the map is left out of the .mtl file."
                      << std::endl;
        } else if (written.normal_map_kind == NORMAL_MAP_TANGENT_SPACE) {
            // "norm" for programs that follow the .mtl extension, and "map_Bump" for those (such as Blender) that read normal maps from it; loadOBJ() takes the "norm" line when both name the same file.
            // Every map is written as its decoded normals at a strength of 1 (see above).
            mtlfstream << "norm " << written.normal_map << std::endl;
            mtlfstream << "map_Bump " << written.normal_map << std::endl;
        }
    }

    objfstream.close();
    mtlfstream.close();

    // Data existence and type were validated above, before any file was opened.
    for (const std::string &label: primitive_dat_fields) {
        std::filesystem::path dat_path = std::filesystem::path(file_path) / (file_stem + "_" + std::string(label) + ".dat");
        std::string datfilename = dat_path.string();
        std::ofstream datout(datfilename);
        if (!datout.is_open()) {
            helios_runtime_error("ERROR (Context::writeOBJ): Could not open file '" + datfilename + "' for writing. Check that the directory exists and that you have write permission.");
        }

        const HeliosDataType type = getPrimitiveDataType(label.c_str());
        for (uint UUID: dat_row_UUIDs) {
            if (type == HELIOS_TYPE_INT) {
                int data;
                getPrimitiveData(UUID, label.c_str(), data);
                datout << data << std::endl;
            } else if (type == HELIOS_TYPE_UINT) {
                uint data;
                getPrimitiveData(UUID, label.c_str(), data);
                datout << data << std::endl;
            } else if (type == HELIOS_TYPE_FLOAT) {
                float data;
                getPrimitiveData(UUID, label.c_str(), data);
                datout << data << std::endl;
            } else if (type == HELIOS_TYPE_DOUBLE) {
                double data;
                getPrimitiveData(UUID, label.c_str(), data);
                datout << data << std::endl;
            } else if (type == HELIOS_TYPE_STRING) {
                std::string data;
                getPrimitiveData(UUID, label.c_str(), data);
                datout << data << std::endl;
            }
        }

        datout.close();
    }
}

void Context::writePrimitiveData(const std::string &filename, const std::vector<std::string> &column_format, bool print_header) const {
    writePrimitiveData(filename, column_format, getAllUUIDs(), print_header);
}

void Context::writePrimitiveData(const std::string &filename, const std::vector<std::string> &column_format, const std::vector<uint> &UUIDs, bool print_header) const {
    std::ofstream file(filename);
    if (!file.is_open()) {
        helios_runtime_error("ERROR (Context::writePrimitiveData): Could not open file '" + filename + "' for writing. Check that the directory exists and that you have write permission.");
    }

    if (print_header) {
        for (const auto &label: column_format) {
            file << label << " ";
        }
        file.seekp(-1, std::ios_base::end);
        file << "\n";
    }

    bool uuidexistswarning = false;
    bool dataexistswarning = false;
    bool datatypewarning = false;

    for (uint UUID: UUIDs) {
        if (!doesPrimitiveExist(UUID)) {
            uuidexistswarning = true;
            continue;
        }
        for (const auto &label: column_format) {
            if (label == "UUID") {
                file << UUID << " ";
                continue;
            }
            if (!doesPrimitiveDataExist(UUID, label.c_str())) {
                dataexistswarning = true;
                file << 0 << " ";
                continue;
            }
            HeliosDataType type = getPrimitiveDataType(label.c_str());
            if (type == HELIOS_TYPE_INT) {
                int data;
                getPrimitiveData(UUID, label.c_str(), data);
                file << data << " ";
            } else if (type == HELIOS_TYPE_UINT) {
                uint data;
                getPrimitiveData(UUID, label.c_str(), data);
                file << data << " ";
            } else if (type == HELIOS_TYPE_FLOAT) {
                float data;
                getPrimitiveData(UUID, label.c_str(), data);
                file << data << " ";
            } else if (type == HELIOS_TYPE_DOUBLE) {
                double data;
                getPrimitiveData(UUID, label.c_str(), data);
                file << data << " ";
            } else if (type == HELIOS_TYPE_STRING) {
                std::string data;
                getPrimitiveData(UUID, label.c_str(), data);
                file << data << " ";
            } else {
                datatypewarning = true;
                file << 0 << " ";
            }
        }
        file.seekp(-1, std::ios_base::end);
        file << "\n";
    }

    if (uuidexistswarning) {
        std::cerr << "WARNING (Context::writePrimitiveData): Vector of UUIDs passed to writePrimitiveData() function contained UUIDs that do not exist, which were skipped." << std::endl;
    }
    if (dataexistswarning) {
        std::cerr << "WARNING (Context::writePrimitiveData): Primitive data requested did not exist for one or more primitives. A default value of 0 was written in these cases." << std::endl;
    }
    if (datatypewarning) {
        std::cerr << "WARNING (Context::writePrimitiveData): Only scalar primitive data types (int, uint, float, double, and string) are supported for this function. A column of 0's was written in these cases." << std::endl;
    }

    file.close();
}

namespace {

    // Parse a date string with '-' or '/' delimiters, or compact 8-digit YYYYMMDD format.
    Date parseDateString(const std::string &datestr, const std::string &date_string_format, size_t row, const std::string &data_file) {

        // Check for compact 8-digit format (no delimiters)
        if (datestr.find('-') == std::string::npos && datestr.find('/') == std::string::npos) {
            if (datestr.size() == 8) {
                // Compact 8-digit date: parse according to format
                int year, month, day;
                if (date_string_format == "YYYYMMDD" || date_string_format == "YYYY-MM-DD") {
                    year = std::stoi(datestr.substr(0, 4));
                    month = std::stoi(datestr.substr(4, 2));
                    day = std::stoi(datestr.substr(6, 2));
                } else if (date_string_format == "DDMMYYYY" || date_string_format == "DD-MM-YYYY" || date_string_format == "DD/MM/YYYY") {
                    day = std::stoi(datestr.substr(0, 2));
                    month = std::stoi(datestr.substr(2, 2));
                    year = std::stoi(datestr.substr(4, 4));
                } else if (date_string_format == "MMDDYYYY" || date_string_format == "MM-DD-YYYY" || date_string_format == "MM/DD/YYYY") {
                    month = std::stoi(datestr.substr(0, 2));
                    day = std::stoi(datestr.substr(2, 2));
                    year = std::stoi(datestr.substr(4, 4));
                } else if (date_string_format == "YYYYDDMM") {
                    year = std::stoi(datestr.substr(0, 4));
                    day = std::stoi(datestr.substr(4, 2));
                    month = std::stoi(datestr.substr(6, 2));
                } else {
                    helios_runtime_error("ERROR (Context::loadTabularTimeseriesData): Invalid date string format '" + date_string_format + "' for compact date on line " + std::to_string(row) + " of file " + data_file + ".");
                }
                if (year < 1000 || month < 1 || month > 12 || day < 1 || day > 31) {
                    helios_runtime_error("ERROR (Context::loadTabularTimeseriesData): Could not parse compact date string on line " + std::to_string(row) + " of file " + data_file + ".");
                }
                return make_Date(day, month, year);
            }
            helios_runtime_error("ERROR (Context::loadTabularTimeseriesData): Could not parse date string on line " + std::to_string(row) + " of file " + data_file +
                                 ". Expected a delimited date (e.g., YYYY-MM-DD) or an 8-digit compact date (e.g., 20260203).");
        }

        // Delimited date: try '-' then '/'
        std::vector<std::string> thisdatestr = separate_string_by_delimiter(datestr, "-");
        if (thisdatestr.size() != 3) {
            thisdatestr = separate_string_by_delimiter(datestr, "/");
        }
        if (thisdatestr.size() != 3) {
            helios_runtime_error("ERROR (Context::loadTabularTimeseriesData): Could not parse date string on line " + std::to_string(row) + " of file " + data_file +
                                 ". It should be in the format YYYY-MM-DD, delimited by either '-' or '/'.");
        }

        std::vector<int> thisdate(3);
        for (int i = 0; i < 3; i++) {
            if (!parse_int(thisdatestr.at(i), thisdate.at(i))) {
                helios_runtime_error("ERROR (Context::loadTabularTimeseriesData): Could not parse date string on line " + std::to_string(row) + " of file " + data_file +
                                     ". It should be in the format YYYY-MM-DD, delimited by either '-' or '/'.");
            }
        }

        int year, month, day;
        if (date_string_format == "YYYYMMDD" || date_string_format == "YYYY-MM-DD") {
            year = thisdate.at(0);
            month = thisdate.at(1);
            day = thisdate.at(2);
        } else if (date_string_format == "YYYYDDMM") {
            year = thisdate.at(0);
            month = thisdate.at(2);
            day = thisdate.at(1);
        } else if (date_string_format == "DDMMYYYY" || date_string_format == "DD-MM-YYYY" || date_string_format == "DD/MM/YYYY") {
            year = thisdate.at(2);
            month = thisdate.at(1);
            day = thisdate.at(0);
        } else if (date_string_format == "MMDDYYYY" || date_string_format == "MM-DD-YYYY" || date_string_format == "MM/DD/YYYY") {
            year = thisdate.at(2);
            month = thisdate.at(0);
            day = thisdate.at(1);
        } else {
            helios_runtime_error("ERROR (Context::loadTabularTimeseriesData): Invalid date string format in file " + data_file + ": " + date_string_format +
                                 ". Must be one of YYYYMMDD, YYYYDDMM, DDMMYYYY, MMDDYYYY (or with - or / delimiters, e.g. YYYY-MM-DD, DD/MM/YYYY).");
        }

        if (year < 1000 || month < 1 || month > 12 || day < 1 || day > 31) {
            helios_runtime_error("ERROR (Context::loadTabularTimeseriesData): Could not parse date string on line " + std::to_string(row) + " of file " + data_file + ".");
        }

        return make_Date(day, month, year);
    }

    // Whether an hour token is in HHMM form: three or more characters, all digits (e.g., 0015, 130, 1300)
    bool isHHMMToken(const std::string &token) {
        const std::string trimmed = trim_whitespace(token);
        if (trimmed.size() < 3) {
            return false;
        }
        for (char c: trimmed) {
            if (!std::isdigit(static_cast<unsigned char>(c))) {
                return false;
            }
        }
        return true;
    }

    // Parse a time string: "HH", "HH:MM", or "HH:MM:SS"
    // Note: may return hour=24 (via direct struct assignment) for midnight rollover; caller must handle.
    Time parseTimeString(const std::string &timestr, size_t row, const std::string &data_file) {
        std::string trimmed = trim_whitespace(timestr);

        std::vector<std::string> parts = separate_string_by_delimiter(trimmed, ":");
        int hour = 0, minute = 0, second = 0;

        if (parts.size() == 1) {
            // Integer hour
            if (!parse_int(parts.at(0), hour)) {
                helios_runtime_error("ERROR (Context::loadTabularTimeseriesData): Could not parse time string '" + timestr + "' on line " + std::to_string(row) + " of file " + data_file + ".");
            }
            // Handle HHMM format (e.g., 1300). Three or more digits are HHMM whatever their value, so that 0015 is 00:15 and not 15:00.
            if (isHHMMToken(parts.at(0)) || hour > 24) {
                int hr_min = hour;
                hour = hr_min / 100;
                minute = hr_min - hour * 100;
            }
        } else if (parts.size() == 2) {
            if (!parse_int(parts.at(0), hour) || !parse_int(parts.at(1), minute)) {
                helios_runtime_error("ERROR (Context::loadTabularTimeseriesData): Could not parse time string '" + timestr + "' on line " + std::to_string(row) + " of file " + data_file + ".");
            }
        } else if (parts.size() == 3) {
            if (!parse_int(parts.at(0), hour) || !parse_int(parts.at(1), minute)) {
                helios_runtime_error("ERROR (Context::loadTabularTimeseriesData): Could not parse time string '" + timestr + "' on line " + std::to_string(row) + " of file " + data_file + ".");
            }
            // Handle fractional seconds by truncating at '.'
            std::string sec_str = parts.at(2);
            size_t dot_pos = sec_str.find('.');
            if (dot_pos != std::string::npos) {
                sec_str = sec_str.substr(0, dot_pos);
            }
            if (!parse_int(sec_str, second)) {
                helios_runtime_error("ERROR (Context::loadTabularTimeseriesData): Could not parse time string '" + timestr + "' on line " + std::to_string(row) + " of file " + data_file + ".");
            }
        } else {
            helios_runtime_error("ERROR (Context::loadTabularTimeseriesData): Could not parse time string '" + timestr + "' on line " + std::to_string(row) + " of file " + data_file + ".");
        }

        // Handle hour=24 by directly setting struct fields (make_Time validates hour < 24)
        if (hour == 24) {
            Time t;
            t.hour = 24;
            t.minute = minute;
            t.second = second;
            return t;
        }

        return make_Time(hour, minute, second);
    }

    // Parse an ISO-8601 datetime string (e.g., "2026-02-03T10:00:00Z" or "2026-02-03T02:00:00-08:00")
    void parseISO8601(const std::string &datetimestr, Date &date, Time &time, float &utc_offset, size_t row, const std::string &data_file) {
        utc_offset = NAN;

        size_t t_pos = datetimestr.find('T');
        if (t_pos == std::string::npos) {
            helios_runtime_error("ERROR (Context::loadTabularTimeseriesData): ISO-8601 datetime string '" + datetimestr + "' on line " + std::to_string(row) + " of file " + data_file + " does not contain 'T' separator.");
        }

        // Parse date part (always YYYY-MM-DD)
        std::string date_part = datetimestr.substr(0, t_pos);
        std::vector<std::string> date_parts = separate_string_by_delimiter(date_part, "-");
        if (date_parts.size() != 3) {
            helios_runtime_error("ERROR (Context::loadTabularTimeseriesData): Could not parse date portion of ISO-8601 string '" + datetimestr + "' on line " + std::to_string(row) + " of file " + data_file + ".");
        }
        int year, month, day;
        if (!parse_int(date_parts.at(0), year) || !parse_int(date_parts.at(1), month) || !parse_int(date_parts.at(2), day)) {
            helios_runtime_error("ERROR (Context::loadTabularTimeseriesData): Could not parse date portion of ISO-8601 string '" + datetimestr + "' on line " + std::to_string(row) + " of file " + data_file + ".");
        }
        date = make_Date(day, month, year);

        // Parse time part + optional timezone
        std::string time_tz = datetimestr.substr(t_pos + 1);

        // Strip and parse timezone suffix
        std::string time_part;
        if (time_tz.back() == 'Z' || time_tz.back() == 'z') {
            time_part = time_tz.substr(0, time_tz.size() - 1);
            utc_offset = 0.0f; // UTC → Helios convention: +West, so UTC = 0
        } else {
            // Look for +/- timezone offset (e.g., +05:30, -08:00)
            // Search from after the hour portion to avoid matching a negative hour (shouldn't happen in ISO-8601 time)
            size_t tz_pos = std::string::npos;
            for (size_t i = 1; i < time_tz.size(); i++) {
                if (time_tz[i] == '+' || time_tz[i] == '-') {
                    tz_pos = i;
                    // Keep searching — we want the last +/- that's part of timezone, not inside time
                    // Actually for ISO-8601, the timezone offset is always at the end, so we want the last occurrence
                }
            }
            if (tz_pos != std::string::npos) {
                time_part = time_tz.substr(0, tz_pos);
                std::string tz_str = time_tz.substr(tz_pos); // e.g., "-08:00" or "+05:30"
                char tz_sign = tz_str[0];
                std::string tz_num = tz_str.substr(1);
                std::vector<std::string> tz_parts = separate_string_by_delimiter(tz_num, ":");
                int tz_hours = 0, tz_minutes = 0;
                if (!tz_parts.empty()) parse_int(tz_parts.at(0), tz_hours);
                if (tz_parts.size() > 1) parse_int(tz_parts.at(1), tz_minutes);
                float iso_offset_hours = static_cast<float>(tz_hours) + static_cast<float>(tz_minutes) / 60.0f;
                if (tz_sign == '-') iso_offset_hours = -iso_offset_hours;
                // Helios convention: UTC_offset is +West. ISO convention: +East.
                // So ISO -08:00 (Pacific) → Helios +8, ISO +05:30 (India) → Helios -5.5
                utc_offset = -iso_offset_hours;
            } else {
                time_part = time_tz; // No timezone info
            }
        }

        // Truncate fractional seconds
        size_t dot_pos = time_part.find('.');
        if (dot_pos != std::string::npos) {
            time_part = time_part.substr(0, dot_pos);
        }

        // Parse the time portion
        time = parseTimeString(time_part, row, data_file);
    }

    // Dispatch combined datetime string parsing based on format
    void parseDatetimeString(const std::string &datetimestr, const std::string &date_string_format,
                             Date &date, Time &time, float &utc_offset, size_t row, const std::string &data_file) {
        utc_offset = NAN;

        if (date_string_format == "ISO8601") {
            parseISO8601(datetimestr, date, time, utc_offset, row, data_file);
            return;
        }

        if (date_string_format == "YYYYMMDDHH") {
            if (datetimestr.size() < 10) {
                helios_runtime_error("ERROR (Context::loadTabularTimeseriesData): YYYYMMDDHH datetime string '" + datetimestr + "' on line " + std::to_string(row) + " of file " + data_file + " is too short.");
            }
            int year = std::stoi(datetimestr.substr(0, 4));
            int month = std::stoi(datetimestr.substr(4, 2));
            int day = std::stoi(datetimestr.substr(6, 2));
            int hour = std::stoi(datetimestr.substr(8, 2));
            date = make_Date(day, month, year);
            time = make_Time(hour, 0, 0);
            return;
        }

        if (date_string_format == "YYYYMMDDHHMM") {
            if (datetimestr.size() < 12) {
                helios_runtime_error("ERROR (Context::loadTabularTimeseriesData): YYYYMMDDHHMM datetime string '" + datetimestr + "' on line " + std::to_string(row) + " of file " + data_file + " is too short.");
            }
            int year = std::stoi(datetimestr.substr(0, 4));
            int month = std::stoi(datetimestr.substr(4, 2));
            int day = std::stoi(datetimestr.substr(6, 2));
            int hour = std::stoi(datetimestr.substr(8, 2));
            int minute = std::stoi(datetimestr.substr(10, 2));
            date = make_Date(day, month, year);
            time = make_Time(hour, minute, 0);
            return;
        }

        // Formats with space separator: "YYYY-MM-DD HH:MM", "DD/MM/YYYY HH:MM", etc.
        // The space has already been rejoined by the caller, so split at space
        size_t space_pos = datetimestr.find(' ');
        if (space_pos != std::string::npos) {
            std::string date_part = datetimestr.substr(0, space_pos);
            std::string time_part = datetimestr.substr(space_pos + 1);

            // Determine the date format portion (strip the time portion from format)
            std::string date_format;
            size_t fmt_space = date_string_format.find(' ');
            if (fmt_space != std::string::npos) {
                date_format = date_string_format.substr(0, fmt_space);
            } else {
                date_format = date_string_format;
            }

            // Normalize date format: "YYYY-MM-DD" → "YYYYMMDD", "DD/MM/YYYY" → "DDMMYYYY", etc.
            // parseDateString handles both delimited and synonym formats
            date = parseDateString(date_part, date_format, row, data_file);
            time = parseTimeString(time_part, row, data_file);
            return;
        }

        helios_runtime_error("ERROR (Context::loadTabularTimeseriesData): Could not parse datetime string '" + datetimestr + "' with format '" + date_string_format + "' on line " + std::to_string(row) + " of file " + data_file + ".");
    }

    // Check if a datetime format string contains a space (i.e., date and time parts separated by space)
    bool datetimeFormatHasSpace(const std::string &format) {
        return format.find(' ') != std::string::npos;
    }

} // anonymous namespace

void Context::loadTabularTimeseriesData(const std::string &data_file, const std::vector<std::string> &col_labels, const std::string &a_delimeter, const std::string &a_date_string_format, uint headerlines) {
    // Resolve file path using project-based resolution
    std::filesystem::path resolved_path = resolveProjectFile(data_file);
    std::string resolved_filename = resolved_path.string();

    std::ifstream datafile(resolved_filename); // open the file

    if (!datafile.is_open()) { // check that file exists
        helios_runtime_error("ERROR (Context::loadTabularTimeseriesData): Weather data file '" + data_file + "' does not exist.");
    }

    int yearcol = -1;
    int DOYcol = -1;
    int datestrcol = -1;
    int datetimecol = -1;
    int hourcol = -1;
    int minutecol = -1;
    int secondcol = -1;
    int timecol = -1;
    std::map<std::string, int> datacols;

    size_t Ncolumns = 0;

    size_t row = headerlines;

    std::vector<std::string> column_labels = col_labels;
    std::string delimiter = a_delimeter;
    std::string date_string_format = a_date_string_format;

    // pre-defined labels for CIMIS weather data files
    if (col_labels.size() == 1 && (col_labels.front() == "CIMIS" || col_labels.front() == "cimis")) {
        column_labels = {
                "", "", "", "date", "hour", "DOY", "ETo", "", "precipitation", "", "net_radiation", "", "vapor_pressure", "", "air_temperature", "", "air_humidity", "", "dew_point", "", "wind_speed", "", "wind_direction", "", "soil_temperature", ""};
        headerlines = 1;
        delimiter = ",";
        date_string_format = "MMDDYYYY";
    }

    // If user specified column labels as an argument, parse them
    if (!column_labels.empty()) {
        int col = 0;
        for (auto &label: column_labels) {
            if (label == "year" || label == "Year") {
                yearcol = col;
            } else if (label == "DOY" || label == "Jul") {
                DOYcol = col;
            } else if (label == "date" || label == "Date") {
                datestrcol = col;
            } else if (label == "datetime" || label == "Datetime" || label == "DateTime") {
                datetimecol = col;
            } else if (label == "hour" || label == "Hour") {
                hourcol = col;
            } else if (label == "minute" || label == "Minute") {
                minutecol = col;
            } else if (label == "second" || label == "Second") {
                secondcol = col;
            } else if (label == "time" || label == "Time") {
                timecol = col;
            } else if (!label.empty()) {
                if (datacols.find(label) == datacols.end()) {
                    datacols[label] = col;
                } else {
                    datacols[label + "_dup"] = col;
                }
            }

            col++;
        }

        Ncolumns = column_labels.size();

        // If column labels were not provided, read the first line of the text file and parse it for labels
    } else {
        if (headerlines == 0) {
            std::cerr << "WARNING (Context::loadTabularTimeseriesData): "
                         "headerlines"
                         " argument was specified as zero, and no column label information was given. Attempting to read the first line to see if it contains label information."
                      << std::endl;
            headerlines++;
        }

        std::string line;
        if (std::getline(datafile, line)) {
            std::vector<std::string> line_parsed = separate_string_by_delimiter(line, delimiter);

            if (line_parsed.empty()) {
                helios_runtime_error("ERROR (Context::loadTabularTimeseriesData): Attempted to parse first line of file for column labels, but it did not contain the specified delimiter.");
            }

            Ncolumns = line_parsed.size();

            for (int col = 0; col < Ncolumns; col++) {
                const std::string &label = line_parsed.at(col);

                if (label == "year" || label == "Year") {
                    yearcol = col;
                } else if (label == "DOY" || label == "Jul") {
                    DOYcol = col;
                } else if (label == "date" || label == "Date") {
                    datestrcol = col;
                } else if (label == "datetime" || label == "Datetime" || label == "DateTime") {
                    datetimecol = col;
                } else if (label == "hour" || label == "Hour") {
                    hourcol = col;
                } else if (label == "minute" || label == "Minute") {
                    minutecol = col;
                } else if (label == "second" || label == "Second") {
                    secondcol = col;
                } else if (label == "time" || label == "Time") {
                    timecol = col;
                } else if (!label.empty()) {
                    if (datacols.find(label) == datacols.end()) {
                        datacols[label] = col;
                    } else {
                        datacols[label + "_dup"] = col;
                    }
                }
            }

            headerlines--;
        } else {
            helios_runtime_error("ERROR (Context::loadTabularTimeseriesData): Attempted to parse first line of file for column labels, but read failed.");
        }

        if (yearcol == -1 && DOYcol == -1 && datestrcol == -1 && datetimecol == -1) {
            helios_runtime_error("ERROR (Context::loadTabularTimeseriesData): Attempted to parse first line of file for column labels, but could not find valid label information.");
        }
    }

    // Validate column combinations
    bool has_date = (datestrcol >= 0) || (yearcol >= 0 && DOYcol >= 0);
    bool has_time = (hourcol >= 0) || (timecol >= 0);
    bool has_datetime = (datetimecol >= 0);

    if (has_datetime && datestrcol >= 0) {
        helios_runtime_error("ERROR (Context::loadTabularTimeseriesData): Cannot specify both 'datetime' and 'date' columns. Use 'datetime' for combined date+time, or 'date' + 'hour'/'time' for separate columns.");
    }
    if (has_datetime && hourcol >= 0) {
        helios_runtime_error("ERROR (Context::loadTabularTimeseriesData): Cannot specify both 'datetime' and 'hour' columns. Use 'datetime' for combined date+time, or 'date' + 'hour' for separate columns.");
    }
    if (has_datetime && timecol >= 0) {
        helios_runtime_error("ERROR (Context::loadTabularTimeseriesData): Cannot specify both 'datetime' and 'time' columns. The 'datetime' column already includes time information.");
    }
    if (!has_datetime && !has_date) {
        helios_runtime_error("ERROR (Context::loadTabularTimeseriesData): The date must be specified by a column labeled 'datetime', 'date', or by two columns labeled 'year' and 'DOY'.");
    }
    if (!has_datetime && !has_time) {
        helios_runtime_error("ERROR (Context::loadTabularTimeseriesData): The time must be specified by a column labeled 'datetime', 'hour', or 'time'.");
    }
    if (datacols.empty()) {
        helios_runtime_error("ERROR (Context::loadTabularTimeseriesData): No columns were found containing data variables (e.g., temperature, humidity, wind speed).");
    }

    // Check if datetime format has a space — we may need to rejoin split columns
    bool datetime_format_has_space = has_datetime && datetimeFormatHasSpace(date_string_format);

    std::string line;

    // skip header lines
    // note: if we read labels from the first header line above, we don't need to skip another line
    for (int i = 0; i < headerlines; i++) {
        std::getline(datafile, line);
    }

    bool utc_offset_set = false;

    WarningAggregator csv_warnings;

    while (std::getline(datafile, line)) { // loop through file to read data
        row++;

        // Skip blank lines wherever they are; a blank line does not end the data
        if (trim_whitespace(line).empty()) {
            continue;
        }

        // separate the line by delimiter
        std::vector<std::string> line_separated = separate_string_by_delimiter(line, delimiter);

        // Handle space-delimited datetime auto-rejoin: if the datetime format contains a space
        // (e.g., "YYYY-MM-DD HH:MM"), the space delimiter will split the datetime into two columns.
        // Rejoin them here.
        if (datetime_format_has_space && datetimecol >= 0 && line_separated.size() == Ncolumns + 1 && datetimecol + 1 < static_cast<int>(line_separated.size())) {
            line_separated[datetimecol] = line_separated[datetimecol] + " " + line_separated[datetimecol + 1];
            line_separated.erase(line_separated.begin() + datetimecol + 1);
        }

        if (line_separated.size() != Ncolumns) {
            helios_runtime_error("ERROR (Context::loadTabularTimeseriesData): Line " + std::to_string(row) + " had " + std::to_string(line_separated.size()) + " columns, but was expecting " + std::to_string(Ncolumns));
        }

        Date date;
        Time time;
        float parsed_utc_offset = NAN;

        if (datetimecol >= 0) {
            // Combined datetime column
            parseDatetimeString(line_separated.at(datetimecol), date_string_format,
                                date, time, parsed_utc_offset, row, data_file);
        } else {
            // Separate date + time columns
            if (yearcol >= 0 && DOYcol >= 0) {
                int DOY = 0;
                if (!parse_int(line_separated.at(DOYcol), DOY)) {
                    helios_runtime_error("ERROR (Context::loadTabularTimeseriesData): Could not parse day of year '" + line_separated.at(DOYcol) + "' on line " + std::to_string(row) + " of file " + data_file + ".");
                }
                if (DOY < 1 || DOY > 366) {
                    helios_runtime_error("ERROR (Context::loadTabularTimeseriesData): Invalid date specified on line " + std::to_string(row) + ".");
                }
                int year = 0;
                if (!parse_int(line_separated.at(yearcol), year)) {
                    helios_runtime_error("ERROR (Context::loadTabularTimeseriesData): Could not parse year '" + line_separated.at(yearcol) + "' on line " + std::to_string(row) + " of file " + data_file + ".");
                }
                if (year < 1000) {
                    helios_runtime_error("ERROR (Context::loadTabularTimeseriesData): Invalid year specified on line " + std::to_string(row) + ".");
                }
                date = make_Date(DOY, year);
            } else if (datestrcol >= 0) {
                date = parseDateString(line_separated.at(datestrcol), date_string_format, row, data_file);
            }

            if (timecol >= 0) {
                time = parseTimeString(line_separated.at(timecol), row, data_file);
            } else if (hourcol >= 0) {
                int hour = 0;
                int minute = 0;
                int second = 0;

                if (!parse_int(line_separated.at(hourcol), hour)) {
                    helios_runtime_error("ERROR (Context::loadTabularTimeseriesData): Could not parse hour string on line " + std::to_string(row) + " of file " + data_file + ".");
                }
                if ((isHHMMToken(line_separated.at(hourcol)) || hour > 24) && minutecol < 0 && secondcol < 0) {
                    int hr_min = hour;
                    hour = hr_min / 100;
                    minute = hr_min - hour * 100;
                }
                if (hour == 24) {
                    hour = 0;
                    date.incrementDay();
                }
                if (minutecol >= 0) {
                    if (!parse_int(line_separated.at(minutecol), minute)) {
                        minute = 0;
                        csv_warnings.addWarning("parse_minute_failed", "Could not parse minute string on line " + std::to_string(row) + " of file " + data_file + ". Setting minute equal to 0.");
                    }
                }
                if (secondcol >= 0) {
                    if (!parse_int(line_separated.at(secondcol), second)) {
                        second = 0;
                        csv_warnings.addWarning("parse_second_failed", "Could not parse second string on line " + std::to_string(row) + " of file " + data_file + ". Setting second equal to 0.");
                    }
                }
                time = make_Time(hour, minute, second);
            }
        }

        // Handle hour=24 rollover
        if (time.hour == 24) {
            time = make_Time(0, time.minute, time.second);
            date.incrementDay();
        }

        // Set UTC offset from ISO-8601 if parsed
        if (!std::isnan(parsed_utc_offset)) {
            if (!utc_offset_set) {
                Location loc = getLocation();
                loc.UTC_offset = parsed_utc_offset;
                setLocation(loc);
                utc_offset_set = true;
            }
        }

        // compile data values
        for (auto &dat: datacols) {
            std::string label = dat.first;
            int col = dat.second;

            float dataval;
            if (!parse_float(line_separated.at(col), dataval)) {
                csv_warnings.addWarning("parse_data_value_failed", "Failed to parse data value as float on line " + std::to_string(row) + ", column " + std::to_string(col + 1) + " of file " + data_file + ". Skipping this value...");
                continue;
            }

            if (label == "air_humidity" && col_labels.size() == 1 && (col_labels.front() == "CIMIS" || col_labels.front() == "cimis")) {
                dataval = dataval / 100.f;
            }

            addTimeseriesData(label.c_str(), dataval, date, time);
        }
    }

    csv_warnings.report(std::cerr);

    datafile.close();
}
