/** \file "InputOutput.cpp" Routines for reading and writing plant geometry in the plant architecture plug-in.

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

#include "PlantArchitecture.h"
#include "PlantArchitectureInternal.h"
#include <numeric>

using namespace helios;

// Helper function for calculating leaf base positions in compound leaves
static float clampOffset(int count_per_axis, float offset) {
    if (count_per_axis > 2) {
        float denom = 0.5f * float(count_per_axis) - 1.f;
        if (offset * denom > 1.f) {
            offset = 1.f / denom;
        }
    }
    return offset;
}

// Name of a build parameter distribution type in the "distribution" attribute of a <build_parameter> tag
static std::string buildParameterDistributionTypeName(BuildParameterDistribution::Type type) {
    switch (type) {
        case BuildParameterDistribution::Type::CONSTANT:
            return "constant";
        case BuildParameterDistribution::Type::UNIFORM:
            return "uniform";
        case BuildParameterDistribution::Type::NORMAL:
            return "normal";
        case BuildParameterDistribution::Type::DISCRETE:
            return "discrete";
    }
    helios_runtime_error("ERROR (buildParameterDistributionTypeName): Unknown build parameter distribution type.");
    return "";
}

// Whitespace-separated floats of an XML tag or attribute value
static std::vector<float> parseFloatList(const std::string &text, const std::string &what, const std::string &calling_function) {
    std::vector<float> values;
    std::istringstream stream(text);
    std::string token;
    while (stream >> token) {
        float value;
        if (!parse_float(token, value)) {
            helios_runtime_error("ERROR (" + calling_function + "): Could not parse '" + token + "' in " + what + " as a number.");
        }
        values.push_back(value);
    }
    return values;
}

// Distribution written by writePlantStructureXML() as a <build_parameter> tag with a "distribution" attribute: the parameters in the tag value, as returned by BuildParameterDistribution::getParameters(),
// and for a discrete distribution an optional "weights" attribute
static BuildParameterDistribution parseBuildParameterDistribution(const pugi::xml_node &build_parameter, const std::string &calling_function) {
    const std::string parameter_name = build_parameter.attribute("name").value();
    const std::string type_name = build_parameter.attribute("distribution").value();
    const std::string what = "the <build_parameter> tag '" + parameter_name + "'";
    const std::vector<float> parameters = parseFloatList(build_parameter.child_value(), what, calling_function);
    const std::vector<float> weights = parseFloatList(build_parameter.attribute("weights").value(), "the weights of " + what, calling_function);

    auto require_parameter_count = [&](size_t count) {
        if (parameters.size() != count) {
            helios_runtime_error("ERROR (" + calling_function + "): A " + type_name + " distribution in " + what + " needs " + std::to_string(count) + " values, but " + std::to_string(parameters.size()) + " were given.");
        }
    };
    if (!weights.empty() && type_name != "discrete") {
        helios_runtime_error("ERROR (" + calling_function + "): " + what + " has weights, which only a discrete distribution takes.");
    }
    if (type_name == "constant") {
        require_parameter_count(1);
        return BuildParameterDistribution::constant(parameters.at(0));
    } else if (type_name == "uniform") {
        require_parameter_count(2);
        return BuildParameterDistribution::uniform(parameters.at(0), parameters.at(1));
    } else if (type_name == "normal") {
        require_parameter_count(4);
        return BuildParameterDistribution::normal(parameters.at(0), parameters.at(1), parameters.at(2), parameters.at(3));
    } else if (type_name == "discrete") {
        return BuildParameterDistribution::discrete(parameters, weights);
    }
    helios_runtime_error("ERROR (" + calling_function + "): " + what + " has an unknown distribution '" + type_name + "'. It must be constant, uniform, normal or discrete.");
    return BuildParameterDistribution::constant(0.f);
}

std::string PlantArchitecture::makeShootString(const std::string &current_string, const std::shared_ptr<Shoot> &shoot, const std::vector<std::shared_ptr<Shoot>> &shoot_tree) const {

    std::string outstring = current_string;

    if (shoot->parent_shoot_ID != -1) {
        outstring += "[";
    }

    outstring += "{" + std::to_string(rad2deg(shoot->base_rotation.pitch)) + "," + std::to_string(rad2deg(shoot->base_rotation.yaw)) + "," + std::to_string(rad2deg(shoot->base_rotation.roll)) + "," +
                 std::to_string(shoot->shoot_parameters.gravitropic_curvature.val() /*\todo */) + "," + shoot->shoot_type_label + "}";

    uint node_number = 0;
    for (auto &phytomer: shoot->phytomers) {

        float length = phytomer->getInternodeLength();
        float radius = phytomer->getInternodeRadius();

        outstring += "Internode(" + std::to_string(length) + "," + std::to_string(radius) + "," + std::to_string(rad2deg(phytomer->internode_pitch)) + "," + std::to_string(rad2deg(phytomer->internode_phyllotactic_angle)) + ")";

        for (uint petiole = 0; petiole < phytomer->petiole_length.size(); petiole++) {

            // A leaf without a petiole is written without a Petiole(), which is how the string says so; its angle off the stem then goes into the leaf pitch.
            float leaf_pitch = phytomer->leaf_rotation.at(petiole).front().pitch;
            if (phytomer->leaf_is_sessile) {
                leaf_pitch -= std::fabs(phytomer->petiole_pitch.at(petiole));
            } else {
                outstring += "Petiole(" + std::to_string(phytomer->petiole_length.at(petiole)) + "," + std::to_string(phytomer->petiole_radii.at(petiole).front()) + "," + std::to_string(rad2deg(phytomer->petiole_pitch.at(petiole))) + ")";
            }

            //\todo If leaf is compound, just using rotation for the first leaf for now rather than adding multiple 'Leaf()' strings for each leaflet.
            outstring += "Leaf(" + std::to_string(phytomer->leaf_size_max.at(petiole).front() * phytomer->current_leaf_scale_factor.at(petiole)) + "," + std::to_string(rad2deg(leaf_pitch)) + "," +
                         std::to_string(rad2deg(phytomer->leaf_rotation.at(petiole).front().yaw)) + "," + std::to_string(rad2deg(phytomer->leaf_rotation.at(petiole).front().roll)) + ")";

            if (shoot->childIDs.find(node_number) != shoot->childIDs.end()) {
                for (int childID: shoot->childIDs.at(node_number)) {
                    outstring = makeShootString(outstring, shoot_tree.at(childID), shoot_tree);
                }
            }
        }

        node_number++;
    }

    if (shoot->parent_shoot_ID != -1) {
        outstring += "]";
    }

    return outstring;
}

std::string PlantArchitecture::getPlantString(uint plantID) const {

    auto plant_shoot_tree = &plant_instances.at(plantID).shoot_tree;

    std::string out_string;

    for (auto &shoot: *plant_shoot_tree) {
        out_string = makeShootString(out_string, shoot, *plant_shoot_tree);
    }

    return out_string;
}

void PlantArchitecture::parseShootArgument(const std::string &shoot_argument, const std::map<std::string, PhytomerParameters> &phytomer_parameters, ShootParameters &shoot_parameters, AxisRotation &base_rotation, std::string &phytomer_label) {

    // shoot argument order {}:
    //  1. shoot base pitch/insertion angle (degrees)
    //  2. shoot base yaw angle (degrees)
    //  3. shoot roll angle (degrees)
    //  4. gravitropic curvature (degrees/meter)
    //  5. [optional] phytomer parameters string

    size_t pos_shoot_start = 0;

    std::string s_argument = shoot_argument;

    pos_shoot_start = s_argument.find(',');
    if (pos_shoot_start == std::string::npos) {
        helios_runtime_error("ERROR (PlantArchitecture::generatePlantFromString): Shoot brackets '{}' does not have the correct number of values given.");
    }
    float insertion_angle = std::stof(s_argument.substr(0, pos_shoot_start));
    s_argument.erase(0, pos_shoot_start + 1);
    base_rotation.pitch = deg2rad(insertion_angle);

    pos_shoot_start = s_argument.find(',');
    if (pos_shoot_start == std::string::npos) {
        helios_runtime_error("ERROR (PlantArchitecture::generatePlantFromString): Shoot brackets '{}' does not have the correct number of values given.");
    }
    float shoot_yaw = std::stof(s_argument.substr(0, pos_shoot_start));
    s_argument.erase(0, pos_shoot_start + 1);
    base_rotation.yaw = deg2rad(shoot_yaw);

    pos_shoot_start = s_argument.find(',');
    if (pos_shoot_start == std::string::npos) {
        helios_runtime_error("ERROR (PlantArchitecture::generatePlantFromString): Shoot brackets '{}' does not have the correct number of values given.");
    }
    float shoot_roll = std::stof(s_argument.substr(0, pos_shoot_start));
    s_argument.erase(0, pos_shoot_start + 1);
    base_rotation.roll = deg2rad(shoot_roll);

    pos_shoot_start = s_argument.find(',');
    if (pos_shoot_start == std::string::npos) {
        helios_runtime_error("ERROR (PlantArchitecture::generatePlantFromString): Shoot brackets '{}' does not have the correct number of values given.");
    }
    float shoot_curvature = std::stof(s_argument.substr(0, pos_shoot_start));
    s_argument.erase(0, pos_shoot_start + 1);
    shoot_parameters.gravitropic_curvature = shoot_curvature;

    if (pos_shoot_start != std::string::npos) { // shoot type argument was given
        pos_shoot_start = s_argument.find(',');
        phytomer_label = s_argument.substr(0, pos_shoot_start);
        s_argument.erase(0, pos_shoot_start + 1);
        if (phytomer_parameters.find(phytomer_label) == phytomer_parameters.end()) {
            helios_runtime_error("ERROR (PlantArchitecture::generatePlantFromString): Phytomer parameters with label " + phytomer_label + " was not provided to PlantArchitecture::generatePlantFromString().");
        }
        shoot_parameters.phytomer_parameters = phytomer_parameters.at(phytomer_label);
    } else { // shoot type argument not given - use first phytomer parameters in the map
        phytomer_label = phytomer_parameters.begin()->first;
        shoot_parameters.phytomer_parameters = phytomer_parameters.begin()->second;
    }
}

void PlantArchitecture::parseInternodeArgument(const std::string &internode_argument, float &internode_radius, float &internode_length, PhytomerParameters &phytomer_parameters) {

    // internode argument order Internode():
    //  1. internode length (m)
    //  2. internode radius (m)
    //  3. internode pitch (degrees)
    //  4. phyllotactic angle (degrees)

    size_t pos_inode_start = 0;

    std::string inode_argument = internode_argument;

    pos_inode_start = inode_argument.find(',');
    if (pos_inode_start == std::string::npos) {
        helios_runtime_error("ERROR (PlantArchitecture::generatePlantFromString): 'Internode()' does not have the correct number of values given.");
    }
    internode_length = std::stof(inode_argument.substr(0, pos_inode_start));
    inode_argument.erase(0, pos_inode_start + 1);

    pos_inode_start = inode_argument.find(',');
    if (pos_inode_start == std::string::npos) {
        helios_runtime_error("ERROR (PlantArchitecture::generatePlantFromString): 'Internode()' does not have the correct number of values given.");
    }
    internode_radius = std::stof(inode_argument.substr(0, pos_inode_start));
    inode_argument.erase(0, pos_inode_start + 1);

    pos_inode_start = inode_argument.find(',');
    if (pos_inode_start == std::string::npos) {
        helios_runtime_error("ERROR (PlantArchitecture::generatePlantFromString): 'Internode()' does not have the correct number of values given.");
    }
    float internode_pitch = std::stof(inode_argument.substr(0, pos_inode_start));
    inode_argument.erase(0, pos_inode_start + 1);
    phytomer_parameters.internode.pitch = internode_pitch;

    pos_inode_start = inode_argument.find(',');
    if (pos_inode_start != std::string::npos) {
        helios_runtime_error("ERROR (PlantArchitecture::generatePlantFromString): 'Internode()' does not have the correct number of values given.");
    }
    float internode_phyllotaxis = std::stof(inode_argument.substr(0, pos_inode_start));
    inode_argument.erase(0, pos_inode_start + 1);
    phytomer_parameters.internode.phyllotactic_angle = internode_phyllotaxis;
}

void PlantArchitecture::parsePetioleArgument(const std::string &petiole_argument, PhytomerParameters &phytomer_parameters) {

    // petiole argument order Petiole():
    //  1. petiole length (m)
    //  2. petiole radius (m)
    //  3. petiole pitch (degrees)

    if (petiole_argument.empty()) {
        phytomer_parameters.petiole.length = 0;
        return;
    }

    size_t pos_petiole_start = 0;

    std::string pet_argument = petiole_argument;

    pos_petiole_start = pet_argument.find(',');
    if (pos_petiole_start == std::string::npos) {
        helios_runtime_error("ERROR (PlantArchitecture::generatePlantFromString): 'Petiole()' does not have the correct number of values given.");
    }
    float petiole_length = std::stof(pet_argument.substr(0, pos_petiole_start));
    pet_argument.erase(0, pos_petiole_start + 1);
    phytomer_parameters.petiole.length = petiole_length;

    pos_petiole_start = pet_argument.find(',');
    if (pos_petiole_start == std::string::npos) {
        helios_runtime_error("ERROR (PlantArchitecture::generatePlantFromString): 'Petiole()' does not have the correct number of values given.");
    }
    float petiole_radius = std::stof(pet_argument.substr(0, pos_petiole_start));
    pet_argument.erase(0, pos_petiole_start + 1);
    phytomer_parameters.petiole.radius = petiole_radius;

    pos_petiole_start = pet_argument.find(',');
    if (pos_petiole_start != std::string::npos) {
        helios_runtime_error("ERROR (PlantArchitecture::generatePlantFromString): 'Petiole()' does not have the correct number of values given.");
    }
    float petiole_pitch = std::stof(pet_argument.substr(0, pos_petiole_start));
    pet_argument.erase(0, pos_petiole_start + 1);
    phytomer_parameters.petiole.pitch = petiole_pitch;
}

void PlantArchitecture::parseLeafArgument(const std::string &leaf_argument, PhytomerParameters &phytomer_parameters) {

    // leaf argument order Leaf():
    //  1. leaf scale factor
    //  2. leaf pitch (degrees)
    //  3. leaf yaw (degrees)
    //  4. leaf roll (degrees)

    if (leaf_argument.empty()) {
        phytomer_parameters.leaf.prototype_scale = 0;
        return;
    }

    size_t pos_leaf_start = 0;

    std::string l_argument = leaf_argument;

    pos_leaf_start = l_argument.find(',');
    if (pos_leaf_start == std::string::npos) {
        helios_runtime_error("ERROR (PlantArchitecture::generatePlantFromString): 'Leaf()' does not have the correct number of values given.");
    }
    float leaf_scale = std::stof(l_argument.substr(0, pos_leaf_start));
    l_argument.erase(0, pos_leaf_start + 1);
    phytomer_parameters.leaf.prototype_scale = leaf_scale;

    pos_leaf_start = l_argument.find(',');
    if (pos_leaf_start == std::string::npos) {
        helios_runtime_error("ERROR (PlantArchitecture::generatePlantFromString): 'Leaf()' does not have the correct number of values given.");
    }
    float leaf_pitch = std::stof(l_argument.substr(0, pos_leaf_start));
    l_argument.erase(0, pos_leaf_start + 1);
    phytomer_parameters.leaf.pitch = leaf_pitch;

    pos_leaf_start = l_argument.find(',');
    if (pos_leaf_start == std::string::npos) {
        helios_runtime_error("ERROR (PlantArchitecture::generatePlantFromString): 'Leaf()' does not have the correct number of values given.");
    }
    float leaf_yaw = std::stof(l_argument.substr(0, pos_leaf_start));
    l_argument.erase(0, pos_leaf_start + 1);
    phytomer_parameters.leaf.yaw = leaf_yaw;

    pos_leaf_start = l_argument.find(',');
    if (pos_leaf_start != std::string::npos) {
        helios_runtime_error("ERROR (PlantArchitecture::generatePlantFromString): 'Leaf()' does not have the correct number of values given.");
    }
    float leaf_roll = std::stof(l_argument.substr(0, pos_leaf_start));
    l_argument.erase(0, pos_leaf_start + 1);
    phytomer_parameters.leaf.roll = leaf_roll;
}

size_t findShootClosingBracket(const std::string &lstring) {

    size_t pos_close = std::string::npos;
    size_t pos_open = lstring.find_first_of('[', 0);
    if (pos_open == std::string::npos) {
        return pos_close;
    }

    size_t pos = pos_open;
    int count = 1;
    while (count > 0) {
        pos++;
        if (lstring[pos] == '[') {
            count++;
        } else if (lstring[pos] == ']') {
            count--;
        }
        if (pos == lstring.length()) {
            return pos_close;
        }
    }
    if (count == 0) {
        pos_close = pos;
    }
    return pos_close; // Return the position of the closing bracket
}

void PlantArchitecture::parseStringShoot(const std::string &LString_shoot, uint plantID, int parentID, uint parent_node, const std::map<std::string, PhytomerParameters> &phytomer_parameters, ShootParameters &shoot_parameters) {

    std::string lstring_tobeparsed = LString_shoot;

    size_t pos_inode_start = 0;
    std::string inode_delimiter = "Internode(";
    std::string petiole_delimiter = "Petiole(";
    std::string leaf_delimiter = "Leaf(";
    bool base_shoot = true;
    uint baseID;
    AxisRotation shoot_base_rotation;

    // parse shoot arguments
    if (LString_shoot.front() != '{') {
        helios_runtime_error("ERROR (PlantArchitecture::parseStringShoot): Shoot string is not formatted correctly. All shoots should start with a curly bracket containing two arguments {X,Y}.");
    }
    size_t pos_shoot_end = lstring_tobeparsed.find('}');
    std::string shoot_argument = lstring_tobeparsed.substr(1, pos_shoot_end - 1);
    std::string phytomer_label;
    parseShootArgument(shoot_argument, phytomer_parameters, shoot_parameters, shoot_base_rotation, phytomer_label);
    lstring_tobeparsed.erase(0, pos_shoot_end + 1);

    uint shoot_node_count = 0;
    while ((pos_inode_start = lstring_tobeparsed.find(inode_delimiter)) != std::string::npos) {

        if (pos_inode_start != 0) {
            helios_runtime_error("ERROR (PlantArchitecture::parseStringShoot): Shoot string is not formatted correctly.");
        }

        size_t pos_inode_end = lstring_tobeparsed.find(')');
        std::string inode_argument = lstring_tobeparsed.substr(pos_inode_start + inode_delimiter.length(), pos_inode_end - pos_inode_start - inode_delimiter.length());
        float internode_radius = 0;
        float internode_length = 0;
        parseInternodeArgument(inode_argument, internode_radius, internode_length, shoot_parameters.phytomer_parameters);
        lstring_tobeparsed.erase(0, pos_inode_end + 1);

        size_t pos_petiole_start = lstring_tobeparsed.find(petiole_delimiter);
        size_t pos_petiole_end = lstring_tobeparsed.find(')');
        std::string petiole_argument;
        if (pos_petiole_start == 0) {
            petiole_argument = lstring_tobeparsed.substr(pos_petiole_start + petiole_delimiter.length(), pos_petiole_end - pos_petiole_start - petiole_delimiter.length());
        } else {
            petiole_argument = "";
        }
        parsePetioleArgument(petiole_argument, shoot_parameters.phytomer_parameters);
        if (pos_petiole_start == 0) {
            lstring_tobeparsed.erase(0, pos_petiole_end + 1);
        }

        size_t pos_leaf_start = lstring_tobeparsed.find(leaf_delimiter);
        size_t pos_leaf_end = lstring_tobeparsed.find(')');
        std::string leaf_argument;
        if (pos_leaf_start == 0) {
            leaf_argument = lstring_tobeparsed.substr(pos_leaf_start + leaf_delimiter.length(), pos_leaf_end - pos_leaf_start - leaf_delimiter.length());
        } else {
            leaf_argument = "";
        }
        parseLeafArgument(leaf_argument, shoot_parameters.phytomer_parameters);
        if (pos_leaf_start == 0) {
            lstring_tobeparsed.erase(0, pos_leaf_end + 1);
        }

        // override phytomer creation function
        shoot_parameters.phytomer_parameters.phytomer_creation_function = nullptr;

        if (base_shoot) { // this is the first phytomer of the shoot
            //            defineShootType("shoot_"+phytomer_label, shoot_parameters);
            defineShootType(phytomer_label, shoot_parameters); //*testing*

            if (parentID < 0) { // this is the first shoot of the plant
                //                baseID = addBaseStemShoot(plantID, 1, shoot_base_rotation, internode_radius, internode_length, 1.f, 1.f, 0, "shoot_" + phytomer_label);
                baseID = addBaseStemShoot(plantID, 1, shoot_base_rotation, internode_radius, internode_length, 1.f, 1.f, 0, phytomer_label); //*testing*
            } else { // this is a child of an existing shoot
                //                baseID = addChildShoot(plantID, parentID, parent_node, 1, shoot_base_rotation, internode_radius, internode_length, 1.f, 1.f, 0, "shoot_" + phytomer_label, 0);
                baseID = addChildShoot(plantID, parentID, parent_node, 1, shoot_base_rotation, internode_radius, internode_length, 1.f, 1.f, 0, phytomer_label, 0); //*testing*
            }

            base_shoot = false;
        } else {
            appendPhytomerToShoot(plantID, baseID, shoot_parameters.phytomer_parameters, internode_radius, internode_length, 1, 1);
        }

        while (!lstring_tobeparsed.empty() && lstring_tobeparsed.substr(0, 1) == "[") {
            size_t pos_shoot_bracket_end = findShootClosingBracket(lstring_tobeparsed);
            if (pos_shoot_bracket_end == std::string::npos) {
                helios_runtime_error("ERROR (PlantArchitecture::parseStringShoot): Shoot string is not formatted correctly. Shoots must be closed with a ']'.");
            }
            std::string lstring_child = lstring_tobeparsed.substr(1, pos_shoot_bracket_end - 1);
            parseStringShoot(lstring_child, plantID, (int) baseID, shoot_node_count, phytomer_parameters, shoot_parameters);
            lstring_tobeparsed.erase(0, pos_shoot_bracket_end + 1);
        }

        shoot_node_count++;
    }
}

uint PlantArchitecture::generatePlantFromString(const std::string &generation_string, const PhytomerParameters &phytomer_parameters) {
    std::map<std::string, PhytomerParameters> phytomer_parameters_map;
    phytomer_parameters_map["default"] = phytomer_parameters;
    return generatePlantFromString(generation_string, phytomer_parameters_map);
}

uint PlantArchitecture::generatePlantFromString(const std::string &generation_string, const std::map<std::string, PhytomerParameters> &phytomer_parameters) {
    rejectStructuralOperationInCallback("generatePlantFromString");
    StructuralOperationScope structural_operation_scope(this);

    // check that first characters are 'Internode'
    if (generation_string.front() != '{') {
        helios_runtime_error("ERROR (PlantArchitecture::generatePlantFromString): First character of string must be '{'");
    }

    ShootParameters shoot_parameters(context_ptr->getRandomGenerator());
    shoot_parameters.max_nodes = 200;
    shoot_parameters.vegetative_bud_break_probability_min = 0;
    shoot_parameters.vegetative_bud_break_time = 0;
    shoot_parameters.phyllochron_min = 0;

    // assign default phytomer parameters. This can be changed later if the optional phytomer parameters label is provided in the shoot argument '{}'.
    if (phytomer_parameters.empty()) {
        helios_runtime_error("ERROR (PlantArchitecture::generatePlantFromString): Phytomer parameters must be provided.");
    }

    uint plantID;

    plantID = addPlantInstance(nullorigin, 0);

    size_t pos_first_child_shoot = generation_string.find('[');

    if (pos_first_child_shoot == std::string::npos) {
        pos_first_child_shoot = generation_string.length();
    }

    parseStringShoot(generation_string, plantID, -1, 0, phytomer_parameters, shoot_parameters);


    return plantID;
}

void PlantArchitecture::writePlantStructureXML(uint plantID, const std::string &filename) const {

    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::writePlantStructureXML): Plant ID " + std::to_string(plantID) + " does not exist.");
    }
    rejectPosedPlant(plantID, "writePlantStructureXML");

    std::string output_file = filename;
    if (!validateOutputPath(output_file, {".xml", ".XML"})) {
        helios_runtime_error("ERROR (PlantArchitecture::writePlantStructureXML): Could not open file " + filename + " for writing. Make sure the directory exists and is writable.");
    } else if (getFileName(output_file).empty()) {
        helios_runtime_error("ERROR (PlantArchitecture::writePlantStructureXML): The output file given was a directory. This argument should be the path to a file not to a directory.");
    }

    std::ofstream output_xml(filename);

    if (!output_xml.is_open()) {
        helios_runtime_error("ERROR (PlantArchitecture::writePlantStructureXML): Could not open file " + filename + " for writing. Make sure the directory exists and is writable.");
    }

    output_xml << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>" << std::endl;
    output_xml << "<helios>" << std::endl;
    output_xml << "\t<plant_instance ID=\"" << plantID << "\">" << std::endl;

    output_xml << "\t\t<base_position> " << plant_instances.at(plantID).base_position.x << " " << plant_instances.at(plantID).base_position.y << " " << plant_instances.at(plantID).base_position.z << " </base_position>" << std::endl;
    output_xml << "\t\t<plant_age> " << plant_instances.at(plantID).current_age << " </plant_age>" << std::endl;
    // Where the plant is in its season. With the per-shoot, per-phytomer and per-bud state written below, this lets a plant
    // that is read back carry on from where it was saved; without it every shoot came back dormant with the season clock at
    // zero, so the first time step broke dormancy again -- turning fruit back into flower buds and re-sampling every bud.
    output_xml << "\t\t<time_since_dormancy> " << plant_instances.at(plantID).time_since_dormancy << " </time_since_dormancy>" << std::endl;

    // Phenological thresholds. These are set by setPlantPhenologicalThresholds() (called by every library
    // builder) and are not derivable from the shoot structure, so they must be persisted or a restored
    // plant silently falls back to the "no phenology scheduled" PlantInstance defaults. Readers treat
    // these tags as optional, so files written before they existed still load.
    output_xml << "\t\t<dd_to_dormancy_break> " << plant_instances.at(plantID).dd_to_dormancy_break << " </dd_to_dormancy_break>" << std::endl;
    output_xml << "\t\t<dd_to_flower_initiation> " << plant_instances.at(plantID).dd_to_flower_initiation << " </dd_to_flower_initiation>" << std::endl;
    output_xml << "\t\t<dd_to_flower_opening> " << plant_instances.at(plantID).dd_to_flower_opening << " </dd_to_flower_opening>" << std::endl;
    output_xml << "\t\t<dd_to_fruit_set> " << plant_instances.at(plantID).dd_to_fruit_set << " </dd_to_fruit_set>" << std::endl;
    output_xml << "\t\t<dd_to_fruit_maturity> " << plant_instances.at(plantID).dd_to_fruit_maturity << " </dd_to_fruit_maturity>" << std::endl;
    output_xml << "\t\t<dd_to_dormancy> " << plant_instances.at(plantID).dd_to_dormancy << " </dd_to_dormancy>" << std::endl;
    output_xml << "\t\t<max_leaf_lifespan> " << plant_instances.at(plantID).max_leaf_lifespan << " </max_leaf_lifespan>" << std::endl;
    output_xml << "\t\t<is_evergreen> " << plant_instances.at(plantID).is_evergreen << " </is_evergreen>" << std::endl;
    // Spread of the phenological events (see setPlantPhenologicalSpread()), written only when set so that files of plants without one are unchanged
    if (plant_instances.at(plantID).budbreak_duration > 0.f || plant_instances.at(plantID).flowering_duration > 0.f || plant_instances.at(plantID).fruit_maturity_duration > 0.f) {
        output_xml << "\t\t<budbreak_duration> " << plant_instances.at(plantID).budbreak_duration << " </budbreak_duration>" << std::endl;
        output_xml << "\t\t<flowering_duration> " << plant_instances.at(plantID).flowering_duration << " </flowering_duration>" << std::endl;
        output_xml << "\t\t<fruit_maturity_duration> " << plant_instances.at(plantID).fruit_maturity_duration << " </fruit_maturity_duration>" << std::endl;
    }
    if (plant_instances.at(plantID).minimum_leaf_texture_stage > 0) {
        output_xml << "\t\t<minimum_leaf_texture_stage> " << plant_instances.at(plantID).minimum_leaf_texture_stage << " </minimum_leaf_texture_stage>" << std::endl;
    }

    // Maximum age, beyond which advanceTime() stops growing the plant. Like the thresholds above it is
    // not derivable from the shoot structure, so without this tag a plant written and read back would
    // silently revert to the PlantInstance default of 999. Optional on read, so older files still load.
    output_xml << "\t\t<max_age> " << plant_instances.at(plantID).max_age << " </max_age>" << std::endl;

    // Build parameters the plant was built with. Some are read as the plant grows -- its flower and fruit prototypes are built from them -- so a plant read back
    // without them would grow differently, for example with default-sized fruit. They are written with enough digits to read back as the same float, so that the
    // restored plant shares the cached prototypes of the one it was written from, and with the library model that declares them so that they can be validated on
    // reading. Optional on read, so older files still load. A structure parameter given as a distribution is written as the value sampled for this plant, and an organ parameter given as one is written as
    // the distribution, with a "distribution" attribute, since the plant's flower and fruit prototypes are sampled from it.
    const PlantInstance &written_plant = plant_instances.at(plantID);
    if (plant_builders.find(written_plant.plant_name) != plant_builders.end()) { // also names the plant read back, whose organs take their default spectra from the model
        output_xml << "\t\t<plant_model> " << written_plant.plant_name << " </plant_model>" << std::endl;
    }
    if (!written_plant.build_parameters.empty() || !written_plant.organ_build_parameters.empty()) {
        const std::streamsize previous_precision = output_xml.precision(std::numeric_limits<float>::max_digits10);
        for (const auto &[parameter_name, value]: written_plant.build_parameters) {
            output_xml << "\t\t<build_parameter name=\"" << parameter_name << "\"> " << value << " </build_parameter>" << std::endl;
        }
        for (const auto &[parameter_name, distribution]: written_plant.organ_build_parameters) {
            if (distribution.getType() == BuildParameterDistribution::Type::CONSTANT) {
                continue;
            }
            output_xml << "\t\t<build_parameter name=\"" << parameter_name << "\" distribution=\"" << buildParameterDistributionTypeName(distribution.getType()) << "\"";
            if (!distribution.getWeights().empty()) {
                output_xml << " weights=\"";
                for (size_t i = 0; i < distribution.getWeights().size(); i++) {
                    output_xml << (i == 0 ? "" : " ") << distribution.getWeights().at(i);
                }
                output_xml << "\"";
            }
            output_xml << ">";
            for (float value: distribution.getParameters()) {
                output_xml << " " << value;
            }
            output_xml << " </build_parameter>" << std::endl;
        }
        output_xml.precision(previous_precision);
    }

    // Leaf inclination distribution this plant is being steered toward, if any. Like the thresholds and
    // max_age above it is plant-scale configuration rather than geometry, and it is not recoverable from the
    // shoot structure: the plant's species is not written to the file, so a plant built from a library model
    // that declares a measured distribution would otherwise come back untracked and drift off the
    // distribution as soon as it was grown any further.
    //
    // Written only when elevation tracking is actually in effect, so that a plant tracking azimuth only does
    // not emit the placeholder (1,1) its tracker holds for the axis it is not steering.
    if (plant_instances.at(plantID).leaf_angle_tracking_enabled && plant_instances.at(plantID).leaf_angle_tracker.track_elevation) {
        output_xml << "\t\t<leaf_inclination_Beta_distribution> " << plant_instances.at(plantID).leaf_angle_tracker.Beta_mu_inclination << " " << plant_instances.at(plantID).leaf_angle_tracker.Beta_nu_inclination
                   << " </leaf_inclination_Beta_distribution>" << std::endl;
    }

    for (auto &shoot: plant_instances.at(plantID).shoot_tree) {
        // A pruned shoot keeps its slot in shoot_tree so that shoot IDs stay stable, but it has no
        // phytomers and no geometry left in the Context. Writing it produced a <shoot> element with no
        // content that the reader then rebuilt as a live shoot. Its children were pruned with it, so
        // skipping it never orphans a surviving shoot.
        if (shoot->isPruned()) {
            continue;
        }

        output_xml << "\t\t<shoot ID=\"" << shoot->ID << "\">" << std::endl;
        output_xml << "\t\t\t<shoot_type_label> " << shoot->shoot_type_label << " </shoot_type_label>" << std::endl;
        output_xml << "\t\t\t<parent_shoot_ID> " << shoot->parent_shoot_ID << " </parent_shoot_ID>" << std::endl;
        output_xml << "\t\t\t<parent_node_index> " << shoot->parent_node_index << " </parent_node_index>" << std::endl;
        output_xml << "\t\t\t<parent_petiole_index> " << shoot->parent_petiole_index << " </parent_petiole_index>" << std::endl;
        // Phenological state of the shoot (see <time_since_dormancy> above)
        output_xml << "\t\t\t<is_dormant> " << (shoot->isdormant ? 1 : 0) << " </is_dormant>" << std::endl;
        output_xml << "\t\t\t<dormancy_cycles> " << shoot->dormancy_cycles << " </dormancy_cycles>" << std::endl;
        // A dormant shoot whose floral buds have woken is waiting out its budbreak delay (see setPlantPhenologicalSpread())
        if (shoot->isdormant && shoot->floral_buds_awake) {
            output_xml << "\t\t\t<floral_buds_awake> 1 </floral_buds_awake>" << std::endl;
            output_xml << "\t\t\t<budbreak_delay> " << shoot->budbreak_delay << " </budbreak_delay>" << std::endl;
        }
        output_xml << "\t\t\t<meristem_is_alive> " << (shoot->meristem_is_alive ? 1 : 0) << " </meristem_is_alive>" << std::endl;
        output_xml << "\t\t\t<phyllochron_counter> " << shoot->phyllochron_counter << " </phyllochron_counter>" << std::endl;
        output_xml << "\t\t\t<nodes_this_season> " << shoot->nodes_this_season << " </nodes_this_season>" << std::endl;
        output_xml << "\t\t\t<base_rotation> " << rad2deg(shoot->base_rotation.pitch) << " " << rad2deg(shoot->base_rotation.yaw) << " " << rad2deg(shoot->base_rotation.roll) << " </base_rotation>" << std::endl;

        // An axis continuation created by appendShoot() is rebuilt below through addChildShoot(), which
        // produces a lateral branch, so the distinction has to be carried explicitly or the reloaded
        // shoot is displaced off its parent's axis. Written only when set, so files for plants with no
        // appended shoots are unchanged and older files -- where an absent tag means "lateral" -- load
        // exactly as before.
        if (shoot->is_axis_continuation) {
            output_xml << "\t\t\t<is_axis_continuation> 1 </is_axis_continuation>" << std::endl;
        }

        // Per-shoot growth state, written only where it departs from the shoot type. A shoot built from
        // measured geometry is governed by a different type than the one its wood was built with, and
        // without this the reloaded plant would revert to being governed by the measurement's own
        // parameters -- growing straight and unbounded where the original grew correctly. Omitting the
        // tags entirely when unset keeps files for ordinary plants unchanged, and readPlantStructureXML()
        // treats an absent tag as "defer to the shoot type", so older files load exactly as before.
        if (!shoot->growth_state.growth_type_label.empty()) {
            output_xml << "\t\t\t<growth_shoot_type_label> " << shoot->growth_state.growth_type_label << " </growth_shoot_type_label>" << std::endl;
        }
        if (shoot->growth_state.max_nodes_growth_cap >= 0) {
            output_xml << "\t\t\t<max_nodes_growth_cap> " << shoot->growth_state.max_nodes_growth_cap << " </max_nodes_growth_cap>" << std::endl;
        }
        if (shoot->growth_state.max_nodes_per_season_growth_cap >= 0) {
            output_xml << "\t\t\t<max_nodes_per_season_growth_cap> " << shoot->growth_state.max_nodes_per_season_growth_cap << " </max_nodes_per_season_growth_cap>" << std::endl;
        }
        if (shoot->growth_state.internode_radius_cap > 0.f) {
            output_xml << "\t\t\t<internode_radius_cap> " << shoot->growth_state.internode_radius_cap << " </internode_radius_cap>" << std::endl;
        }

        // A shoot whose geometry was prescribed cannot be rebuilt from lengths and angles alone. Every other
        // shoot is an extrapolation -- a base rotation, then curvature integrated forward -- so its path
        // follows from the values already written. A prescribed shoot's path IS the data: its base rotation is
        // identically zero and its direction lives only in the measured node positions. Without them the
        // reader re-integrated from the default axis and stood the whole branch upright, preserving internode
        // lengths but discarding the measured shape.
        if (shoot->growth_state.geometry_is_prescribed) {
            // One node per PHYTOMER, which is what addShootFromNodePositions() consumes on the way back in.
            // The shoot's vertex list is not that list: each phytomer stores its internode subdivided into
            // internode.length_segments pieces, so writing it flattened handed the reader one node per
            // SEGMENT and it rebuilt the shoot with length_segments times as many phytomers, each that
            // fraction of its measured length. The path and endpoints were reproduced exactly, so only the
            // phytomer count gave it away. Taking the base node and each phytomer's last node loses nothing:
            // a prescribed internode is straight between its endpoints and its intermediate nodes are their
            // linear interpolation, which the reader regenerates.
            std::vector<vec3> prescribed_nodes;
            std::vector<float> prescribed_radii;
            prescribed_nodes.push_back(shoot->shoot_internode_vertices.front().front());
            prescribed_radii.push_back(shoot->shoot_internode_radii.front().front());
            for (uint node_phytomer = 0; node_phytomer < shoot->shoot_internode_vertices.size(); node_phytomer++) {
                prescribed_nodes.push_back(shoot->shoot_internode_vertices.at(node_phytomer).back());
                prescribed_radii.push_back(shoot->shoot_internode_radii.at(node_phytomer).back());
            }
            output_xml << "\t\t\t<prescribed_internode_nodes>";
            for (const vec3 &node: prescribed_nodes) {
                output_xml << " " << node.x << " " << node.y << " " << node.z;
            }
            output_xml << " </prescribed_internode_nodes>" << std::endl;
            output_xml << "\t\t\t<prescribed_internode_radii>";
            for (const float radius: prescribed_radii) {
                output_xml << " " << radius;
            }
            output_xml << " </prescribed_internode_radii>" << std::endl;
        }

        uint phytomer_index = 0;

        // Writes the floral buds a petiole subtends, as <floral_bud> nodes.
        auto writeFloralBuds = [&](const std::shared_ptr<Phytomer> &phytomer, uint petiole) {
            if (petiole >= phytomer->floral_buds.size()) {
                return;
            }
            for (uint bud = 0; bud < phytomer->floral_buds.at(petiole).size(); bud++) {
                const FloralBud &fbud = phytomer->floral_buds.at(petiole).at(bud);

                output_xml << "\t\t\t\t\t\t<floral_bud>" << std::endl;

                // Write bud state and indices
                output_xml << "\t\t\t\t\t\t\t<bud_state>" << static_cast<int>(fbud.state) << "</bud_state>" << std::endl;
                output_xml << "\t\t\t\t\t\t\t<parent_index>" << fbud.parent_index << "</parent_index>" << std::endl;
                output_xml << "\t\t\t\t\t\t\t<bud_index>" << fbud.bud_index << "</bud_index>" << std::endl;
                output_xml << "\t\t\t\t\t\t\t<is_terminal>" << (fbud.isterminal ? 1 : 0) << "</is_terminal>" << std::endl;

                // Write fruit scale factor
                output_xml << "\t\t\t\t\t\t\t<current_fruit_scale_factor>" << fbud.current_fruit_scale_factor << "</current_fruit_scale_factor>" << std::endl;
                // The bud's clocks (see <time_since_dormancy> above)
                output_xml << "\t\t\t\t\t\t\t<bud_time_counter>" << fbud.time_counter << "</bud_time_counter>" << std::endl;
                output_xml << "\t\t\t\t\t\t\t<bud_age>" << fbud.age << "</bud_age>" << std::endl;
                output_xml << "\t\t\t\t\t\t\t<previous_fruit_scale_factor>" << fbud.previous_fruit_scale_factor << "</previous_fruit_scale_factor>" << std::endl;
                // The bud's place in the plant's flowering and fruit-maturity windows (see setPlantPhenologicalSpread())
                if (fbud.flowering_delay > 0.f) {
                    output_xml << "\t\t\t\t\t\t\t<bud_flowering_delay>" << fbud.flowering_delay << "</bud_flowering_delay>" << std::endl;
                }
                if (fbud.fruit_maturity_delay > 0.f) {
                    output_xml << "\t\t\t\t\t\t\t<bud_fruit_maturity_delay>" << fbud.fruit_maturity_delay << "</bud_fruit_maturity_delay>" << std::endl;
                }
                // Written even at its default of -1, so the reader can tell a saved default from a file written before the tag existed
                output_xml << "\t\t\t\t\t\t\t<bud_inflorescence_maturity_period>" << fbud.dd_to_inflorescence_maturity << "</bud_inflorescence_maturity_period>" << std::endl;

                // Write peduncle parameters
                // Note: Write the STORED VALUES that were actually used for this peduncle geometry
                output_xml << "\t\t\t\t\t\t\t<peduncle>" << std::endl;
                if (petiole < phytomer->peduncle_length.size() && bud < phytomer->peduncle_length.at(petiole).size()) {
                    output_xml << "\t\t\t\t\t\t\t\t<length>" << phytomer->peduncle_length.at(petiole).at(bud) << "</length>" << std::endl;
                    output_xml << "\t\t\t\t\t\t\t\t<radius>" << phytomer->peduncle_radius.at(petiole).at(bud) << "</radius>" << std::endl;
                    output_xml << "\t\t\t\t\t\t\t\t<pitch>" << phytomer->peduncle_pitch.at(petiole).at(bud) << "</pitch>" << std::endl;
                    output_xml << "\t\t\t\t\t\t\t\t<curvature>" << phytomer->peduncle_curvature.at(petiole).at(bud) << "</curvature>" << std::endl;
                    output_xml << "\t\t\t\t\t\t\t\t<roll>" << phytomer->peduncle_roll.at(petiole).at(bud) << "</roll>" << std::endl;
                    output_xml << "\t\t\t\t\t\t\t\t<yaw>" << phytomer->peduncle_yaw.at(petiole).at(bud) << "</yaw>" << std::endl;
                } else {
                    // Fallback to parameter values if stored values not available
                    output_xml << "\t\t\t\t\t\t\t\t<length>" << phytomer->phytomer_parameters.peduncle.length.val() << "</length>" << std::endl;
                    output_xml << "\t\t\t\t\t\t\t\t<radius>" << phytomer->phytomer_parameters.peduncle.radius.val() << "</radius>" << std::endl;
                    output_xml << "\t\t\t\t\t\t\t\t<pitch>" << phytomer->phytomer_parameters.peduncle.pitch.val() << "</pitch>" << std::endl;
                    output_xml << "\t\t\t\t\t\t\t\t<curvature>" << phytomer->phytomer_parameters.peduncle.curvature.val() << "</curvature>" << std::endl;
                    output_xml << "\t\t\t\t\t\t\t\t<roll>" << phytomer->phytomer_parameters.peduncle.roll.val() << "</roll>" << std::endl;
                    output_xml << "\t\t\t\t\t\t\t\t<yaw>" << phytomer->phytomer_parameters.peduncle.yaw.val() << "</yaw>" << std::endl;
                }

                output_xml << "\t\t\t\t\t\t\t</peduncle>" << std::endl;

                // Swing of the peduncle out of a branch (see PlantArchitecture::enableFruitBranchCollisionAvoidance()), written only when there is one
                if (fbud.contact_swing_angle > 0.f) {
                    output_xml << "\t\t\t\t\t\t\t<peduncle_swing_axis>" << fbud.contact_swing_axis.x << " " << fbud.contact_swing_axis.y << " " << fbud.contact_swing_axis.z << "</peduncle_swing_axis>" << std::endl;
                    output_xml << "\t\t\t\t\t\t\t<peduncle_swing_angle>" << rad2deg(fbud.contact_swing_angle) << "</peduncle_swing_angle>" << std::endl;
                }

                // A peduncle whose centerline is kept through the bud's changes of state, being prescribed or carrying prescribed flowers or fruit, cannot be rebuilt from the parameters above, so its
                // nodes are recorded as they stand (see FloralPlacement)
                if (fbud.peduncle_placement != FloralPlacement::GROWN) {
                    if (fbud.contact_swing_angle != 0.f) {
                        helios_runtime_error("ERROR (PlantArchitecture::writePlantStructureXML): A floral bud whose peduncle is held as placed has been swung by fruit-branch collision avoidance. This is a bug in the plant architecture plug-in.");
                    }
                    const std::vector<vec3> &placed_nodes = phytomer->peduncle_vertices.at(petiole).at(bud);
                    const std::vector<float> &placed_radii = phytomer->peduncle_radii.at(petiole).at(bud);
                    const std::streamsize previous_precision = output_xml.precision(std::numeric_limits<float>::max_digits10);
                    output_xml << "\t\t\t\t\t\t\t<peduncle_placement>" << (fbud.peduncle_placement == FloralPlacement::PRESCRIBED ? "prescribed" : "kept") << "</peduncle_placement>" << std::endl;
                    output_xml << "\t\t\t\t\t\t\t<placed_peduncle_nodes>";
                    for (const vec3 &node: placed_nodes) {
                        output_xml << " " << node.x << " " << node.y << " " << node.z;
                    }
                    output_xml << " </placed_peduncle_nodes>" << std::endl;
                    output_xml << "\t\t\t\t\t\t\t<placed_peduncle_radii>";
                    for (const float radius: placed_radii) {
                        output_xml << " " << radius;
                    }
                    output_xml << " </placed_peduncle_radii>" << std::endl;
                    output_xml.precision(previous_precision);
                }
                if (fbud.prescribed_flower_count > 0) {
                    output_xml << "\t\t\t\t\t\t\t<prescribed_flower_count>" << fbud.prescribed_flower_count << "</prescribed_flower_count>" << std::endl;
                }
                if (fbud.flower_sizes_prescribed) {
                    output_xml << "\t\t\t\t\t\t\t<flower_sizes_prescribed>1</flower_sizes_prescribed>" << std::endl;
                }

                // Write inflorescence parameters
                output_xml << "\t\t\t\t\t\t\t<inflorescence>" << std::endl;
                output_xml << "\t\t\t\t\t\t\t\t<flower_offset>" << phytomer->phytomer_parameters.inflorescence.flower_offset.val() << "</flower_offset>" << std::endl;

                // Write individual flower/fruit positions and rotations
                for (uint i = 0; i < fbud.inflorescence_bases.size(); i++) {
                    output_xml << "\t\t\t\t\t\t\t\t<flower>" << std::endl;
                    // inflorescence_base is now auto-computed during XML reading - not saved to XML
                    // Save pitch, yaw, roll, and azimuth for this flower/fruit
                    if (i < fbud.inflorescence_rotation.size()) {
                        output_xml << "\t\t\t\t\t\t\t\t\t<flower_pitch>" << rad2deg(fbud.inflorescence_rotation.at(i).pitch) << "</flower_pitch>" << std::endl;
                        output_xml << "\t\t\t\t\t\t\t\t\t<flower_yaw>" << rad2deg(fbud.inflorescence_rotation.at(i).yaw) << "</flower_yaw>" << std::endl;
                        output_xml << "\t\t\t\t\t\t\t\t\t<flower_roll>" << rad2deg(fbud.inflorescence_rotation.at(i).roll) << "</flower_roll>" << std::endl;
                        output_xml << "\t\t\t\t\t\t\t\t\t<flower_azimuth>" << rad2deg(fbud.inflorescence_rotation.at(i).azimuth) << "</flower_azimuth>" << std::endl;
                        if (fbud.inflorescence_rotation.at(i).gravity_fraction > 0.f) {
                            output_xml << "\t\t\t\t\t\t\t\t\t<flower_gravity_fraction>" << fbud.inflorescence_rotation.at(i).gravity_fraction << "</flower_gravity_fraction>" << std::endl;
                        }
                        if (i < fbud.inflorescence_rotation.size() && fbud.inflorescence_rotation.at(i).contact_tilt_angle > 0.f) {
                            // Tilt of the fruit out of a branch (see PlantArchitecture::enableFruitBranchCollisionAvoidance()), written only when there is one
                            const AxisRotation &rotation = fbud.inflorescence_rotation.at(i);
                            output_xml << "\t\t\t\t\t\t\t\t\t<flower_contact_tilt_axis>" << rotation.contact_tilt_axis.x << " " << rotation.contact_tilt_axis.y << " " << rotation.contact_tilt_axis.z << "</flower_contact_tilt_axis>" << std::endl;
                            output_xml << "\t\t\t\t\t\t\t\t\t<flower_contact_tilt_angle>" << rad2deg(rotation.contact_tilt_angle) << "</flower_contact_tilt_angle>" << std::endl;
                        }
                    }
                    // Save individual base scale for this flower/fruit
                    if (i < fbud.inflorescence_base_scales.size()) {
                        output_xml << "\t\t\t\t\t\t\t\t\t<flower_base_scale>" << fbud.inflorescence_base_scales.at(i) << "</flower_base_scale>" << std::endl;
                    }
                    // A flower or fruit placed from measurements is recorded by where it is attached and how it is turned (see setPeduncleFlowerGeometry())
                    if (i < fbud.inflorescence_rotation.size() && fbud.inflorescence_rotation.at(i).organ_placement != FloralPlacement::GROWN) {
                        const AxisRotation &rotation = fbud.inflorescence_rotation.at(i);
                        if (rotation.organ_placement != FloralPlacement::PRESCRIBED || rotation.contact_tilt_angle != 0.f) {
                            helios_runtime_error("ERROR (PlantArchitecture::writePlantStructureXML): A flower or fruit is held as posed, or a prescribed one has been tilted by fruit-branch collision avoidance, on a plant that is not posed. This is a bug "
                                                 "in the plant architecture plug-in.");
                        }
                        const std::streamsize previous_precision = output_xml.precision(std::numeric_limits<float>::max_digits10);
                        const vec3 &base = fbud.inflorescence_bases.at(i);
                        output_xml << "\t\t\t\t\t\t\t\t\t<prescribed_flower_base>" << base.x << " " << base.y << " " << base.z << "</prescribed_flower_base>" << std::endl;
                        output_xml << "\t\t\t\t\t\t\t\t\t<prescribed_flower_axis>" << rotation.organ_axis.x << " " << rotation.organ_axis.y << " " << rotation.organ_axis.z << "</prescribed_flower_axis>" << std::endl;
                        output_xml << "\t\t\t\t\t\t\t\t\t<prescribed_flower_normal>" << rotation.organ_normal.x << " " << rotation.organ_normal.y << " " << rotation.organ_normal.z << "</prescribed_flower_normal>" << std::endl;
                        output_xml.precision(previous_precision);
                    }
                    output_xml << "\t\t\t\t\t\t\t\t</flower>" << std::endl;
                }

                output_xml << "\t\t\t\t\t\t\t</inflorescence>" << std::endl;
                output_xml << "\t\t\t\t\t\t</floral_bud>" << std::endl;
            }
        };

        for (auto &phytomer: shoot->phytomers) {

            output_xml << "\t\t\t<phytomer>" << std::endl;
            // How long this phytomer has been alive, in days. Needed because the compliance of a drooping leaf
            // follows its age (LeafPrototype::flexibility_aging), so a reloaded plant whose phytomers all
            // started again from age zero gave its oldest leaves the stiffness of newly emerged ones.
            output_xml << "\t\t\t\t<phytomer_age>" << phytomer->age << "</phytomer_age>" << std::endl;
            // Phenological state of the phytomer and of its vegetative buds (see <time_since_dormancy> above). The bud states are
            // listed petiole by petiole, with a semicolon after each petiole's buds.
            output_xml << "\t\t\t\t<phytomer_is_dormant>" << (phytomer->isdormant ? 1 : 0) << "</phytomer_is_dormant>" << std::endl;
            // Leaf area the node supports, which sets the girth its internode grows to. It counts every leaf the plant has borne above the node, including those shed since, so it cannot be recovered from the
            // leaves in the file.
            output_xml << "\t\t\t\t<downstream_leaf_area>" << phytomer->downstream_leaf_area << "</downstream_leaf_area>" << std::endl;
            output_xml << "\t\t\t\t<vegetative_bud_states>";
            for (const auto &petiole_buds: phytomer->axillary_vegetative_buds) {
                for (const auto &vbud: petiole_buds) {
                    output_xml << " " << static_cast<int>(vbud.state);
                }
                output_xml << " ;";
            }
            output_xml << " </vegetative_bud_states>" << std::endl;
            // Each bud's clock toward breaking into a shoot, and the break time it drew (-1 if it has not drawn one yet), laid out like the states. A drawn break time below zero acts as zero, so
            // it is written as zero and -1 stays free to mean "not drawn".
            output_xml << "\t\t\t\t<vegetative_bud_time_counters>";
            for (const auto &petiole_buds: phytomer->axillary_vegetative_buds) {
                for (const auto &vbud: petiole_buds) {
                    output_xml << " " << vbud.time_counter;
                }
                output_xml << " ;";
            }
            output_xml << " </vegetative_bud_time_counters>" << std::endl;
            output_xml << "\t\t\t\t<vegetative_bud_break_times>";
            for (const auto &petiole_buds: phytomer->axillary_vegetative_buds) {
                for (const auto &vbud: petiole_buds) {
                    output_xml << " " << (vbud.break_time_drawn ? std::max(0.f, vbud.break_time) : -1.f);
                }
                output_xml << " ;";
            }
            output_xml << " </vegetative_bud_break_times>" << std::endl;
            // The shoot each bud has grown, laid out like the states: its ID in this file, -1 for a bud that has not grown one, and -2 for a bud whose shoot has been pruned away and so is not in the file
            output_xml << "\t\t\t\t<vegetative_bud_shoot_IDs>";
            for (const auto &petiole_buds: phytomer->axillary_vegetative_buds) {
                for (const auto &vbud: petiole_buds) {
                    if (vbud.shoot_ID == uint(-1)) {
                        output_xml << " -1";
                    } else if (vbud.shoot_ID >= plant_instances.at(plantID).shoot_tree.size() || plant_instances.at(plantID).shoot_tree.at(vbud.shoot_ID)->isPruned()) {
                        output_xml << " -2";
                    } else {
                        output_xml << " " << vbud.shoot_ID;
                    }
                }
                output_xml << " ;";
            }
            output_xml << " </vegetative_bud_shoot_IDs>" << std::endl;
            // The type of shoot each bud grows, or was considered for, one tag per bud in the same order
            for (const auto &petiole_buds: phytomer->axillary_vegetative_buds) {
                for (const auto &vbud: petiole_buds) {
                    output_xml << "\t\t\t\t<vegetative_bud_shoot_type>" << vbud.shoot_type_label << "</vegetative_bud_shoot_type>" << std::endl;
                }
            }
            // The leaf compliance is drawn from LeafPrototype::flexibility when the phytomer is created, so it cannot be
            // re-derived on reading without replaying the plant's random stream exactly.
            output_xml << "\t\t\t\t<leaf_flexibility>" << phytomer->leaf_flexibility << "</leaf_flexibility>" << std::endl;
            output_xml << "\t\t\t\t<internode>" << std::endl;
            output_xml << "\t\t\t\t\t<internode_length>" << phytomer->getInternodeLength() << "</internode_length>" << std::endl;
            output_xml << "\t\t\t\t\t<internode_radius>" << phytomer->getInternodeRadius() << "</internode_radius>" << std::endl;
            output_xml << "\t\t\t\t\t<internode_pitch>" << rad2deg(phytomer->internode_pitch) << "</internode_pitch>" << std::endl;
            output_xml << "\t\t\t\t\t<internode_phyllotactic_angle>" << rad2deg(phytomer->internode_phyllotactic_angle) << "</internode_phyllotactic_angle>" << std::endl;

            // Additional parameters for reconstruction from parameters
            output_xml << "\t\t\t\t\t<internode_length_max>" << phytomer->internode_length_max << "</internode_length_max>" << std::endl;
            // The arc length each segment was curved over when the internode was built. It cannot be recovered from
            // internode_length_max, which a phytomer creation function may have rescaled since.
            output_xml << "\t\t\t\t\t<internode_curvature_step>" << phytomer->internode_curvature_arc_length_step << "</internode_curvature_step>" << std::endl;

            // Length segments should match perturbation count
            uint length_segments = phytomer->internode_curvature_perturbations.size();
            if (length_segments > 0) {
                output_xml << "\t\t\t\t\t<internode_length_segments>" << length_segments << "</internode_length_segments>" << std::endl;
            } else if (phytomer_index < shoot->shoot_internode_vertices.size()) {
                // Fallback: infer from vertex count (for phytomers with no perturbations)
                if (phytomer_index == 0) {
                    length_segments = shoot->shoot_internode_vertices[phytomer_index].size() - 1;
                } else {
                    length_segments = shoot->shoot_internode_vertices[phytomer_index].size();
                }
                output_xml << "\t\t\t\t\t<internode_length_segments>" << length_segments << "</internode_length_segments>" << std::endl;
            }

            // Radial subdivisions - use default from Context geometry (stored during tube creation)
            // For now, we'll read this from the tube object during reconstruction

            // Save curvature perturbations (semicolon-delimited)
            if (!phytomer->internode_curvature_perturbations.empty()) {
                output_xml << "\t\t\t\t\t<curvature_perturbations>";
                for (size_t i = 0; i < phytomer->internode_curvature_perturbations.size(); i++) {
                    output_xml << phytomer->internode_curvature_perturbations[i];
                    if (i < phytomer->internode_curvature_perturbations.size() - 1)
                        output_xml << ";";
                }
                output_xml << "</curvature_perturbations>" << std::endl;
            }

            // Save yaw perturbations (semicolon-delimited)
            if (!phytomer->internode_yaw_perturbations.empty()) {
                output_xml << "\t\t\t\t\t<yaw_perturbations>";
                for (size_t i = 0; i < phytomer->internode_yaw_perturbations.size(); i++) {
                    output_xml << phytomer->internode_yaw_perturbations[i];
                    if (i < phytomer->internode_yaw_perturbations.size() - 1)
                        output_xml << ";";
                }
                output_xml << "</yaw_perturbations>" << std::endl;
            }

            // Save the azimuthal restoring angles (semicolon-delimited)
            if (!phytomer->internode_azimuthal_restoring_angles.empty()) {
                output_xml << "\t\t\t\t\t<azimuthal_restoring_angles>";
                for (size_t i = 0; i < phytomer->internode_azimuthal_restoring_angles.size(); i++) {
                    output_xml << phytomer->internode_azimuthal_restoring_angles[i];
                    if (i < phytomer->internode_azimuthal_restoring_angles.size() - 1)
                        output_xml << ";";
                }
                output_xml << "</azimuthal_restoring_angles>" << std::endl;
            }

            // Save the gravitropic angles (semicolon-delimited)
            if (!phytomer->internode_gravitropic_angles.empty()) {
                output_xml << "\t\t\t\t\t<gravitropic_angles>";
                for (size_t i = 0; i < phytomer->internode_gravitropic_angles.size(); i++) {
                    output_xml << phytomer->internode_gravitropic_angles[i];
                    if (i < phytomer->internode_gravitropic_angles.size() - 1)
                        output_xml << ";";
                }
                output_xml << "</gravitropic_angles>" << std::endl;
            }

            // Note: internode_vertices and internode_radii are no longer written to XML
            // Internodes are now reconstructed from parameters (length, pitch, phyllotactic_angle, length_max, segments)
            // and stochastic state (curvature_perturbations, yaw_perturbations) during XML reading

            // Removed in Phase 3 - internodes now reconstructed from parameters:
            // if (phytomer_index < shoot->shoot_internode_vertices.size()) {
            //     const auto &vertices = shoot->shoot_internode_vertices[phytomer_index];
            //     output_xml << "\t\t\t\t\t<internode_vertices>";
            //     for (size_t v = 0; v < vertices.size(); v++) {
            //         output_xml << vertices[v].x << " " << vertices[v].y << " " << vertices[v].z;
            //         if (v < vertices.size() - 1) output_xml << ";";
            //     }
            //     output_xml << "</internode_vertices>" << std::endl;
            // }
            // if (phytomer_index < shoot->shoot_internode_radii.size()) {
            //     const auto &radii = shoot->shoot_internode_radii[phytomer_index];
            //     output_xml << "\t\t\t\t\t<internode_radii>";
            //     for (size_t r = 0; r < radii.size(); r++) {
            //         output_xml << radii[r];
            //         if (r < radii.size() - 1) output_xml << ";";
            //     }
            //     output_xml << "</internode_radii>" << std::endl;
            // }

            for (uint petiole = 0; petiole < phytomer->petiole_length.size(); petiole++) {

                output_xml << "\t\t\t\t\t<petiole>" << std::endl;
                output_xml << "\t\t\t\t\t\t<petiole_length>" << phytomer->petiole_length.at(petiole) << "</petiole_length>" << std::endl;
                output_xml << "\t\t\t\t\t\t<petiole_radius>" << phytomer->petiole_radii.at(petiole).front() << "</petiole_radius>" << std::endl;
                output_xml << "\t\t\t\t\t\t<petiole_pitch>" << rad2deg(phytomer->petiole_pitch.at(petiole)) << "</petiole_pitch>" << std::endl;
                output_xml << "\t\t\t\t\t\t<petiole_curvature>" << phytomer->petiole_curvature.at(petiole) << "</petiole_curvature>" << std::endl;
                // A leaf without a petiole is posed in its stem's frame, which its minimal petiole length alone does not reveal. Written only when set, so a file without it reads as before.
                if (phytomer->leaf_is_sessile) {
                    output_xml << "\t\t\t\t\t\t<leaf_is_sessile>1</leaf_is_sessile>" << std::endl;
                }
                // Note: petiole_base_position is no longer written to XML - it is auto-calculated from the parent internode tip during XML reading
                output_xml << "\t\t\t\t\t\t<current_leaf_scale_factor>" << phytomer->current_leaf_scale_factor.at(petiole) << "</current_leaf_scale_factor>" << std::endl;
                // How far the petiole itself has elongated. It is recorded separately from the leaf's fraction because the two advance on separate rates: a petiole elongates on its shoot's internode rate
                // and goes on extending after the blade it carries has stopped, so the leaf's fraction no longer says how much elongating the petiole has left to do.
                output_xml << "\t\t\t\t\t\t<current_petiole_scale_factor>" << phytomer->current_petiole_scale_factor.at(petiole) << "</current_petiole_scale_factor>" << std::endl;

                // Bulk parameters for exact petiole reconstruction
                output_xml << "\t\t\t\t\t\t<petiole_taper>" << phytomer->petiole_taper.at(petiole) << "</petiole_taper>" << std::endl;
                output_xml << "\t\t\t\t\t\t<petiole_length_segments>" << phytomer->phytomer_parameters.petiole.length_segments << "</petiole_length_segments>" << std::endl;
                output_xml << "\t\t\t\t\t\t<petiole_radial_subdivisions>" << phytomer->phytomer_parameters.petiole.radial_subdivisions << "</petiole_radial_subdivisions>" << std::endl;

                // The two axes the petiole was actually built from. Reconstruction used to re-derive these by
                // replaying the rotation chain against the PREVIOUS phytomer's petiole axis, which is a chain
                // that accumulates: a phytomer at the growing tip is reached through every phytomer below it,
                // and any small discrepancy in one is inherited by all of them. Recording the axes directly
                // removes the chain, so a petiole is restored from its own state rather than from its
                // neighbours'. See PlantArchConventionsRotation for what the axes mean.
                output_xml << "\t\t\t\t\t\t<petiole_axis_initial>" << phytomer->petiole_axis_initial.at(petiole).x << " " << phytomer->petiole_axis_initial.at(petiole).y << " " << phytomer->petiole_axis_initial.at(petiole).z
                           << "</petiole_axis_initial>" << std::endl;
                output_xml << "\t\t\t\t\t\t<petiole_rotation_axis>" << phytomer->petiole_rotation_axis.at(petiole).x << " " << phytomer->petiole_rotation_axis.at(petiole).y << " "
                           << phytomer->petiole_rotation_axis.at(petiole).z << "</petiole_rotation_axis>" << std::endl;

                // A centerline set by setPetioleNodePositions() cannot be rebuilt from the length, pitch and curvature above, so its nodes are recorded as given.
                if (petiole < phytomer->petiole_path_prescribed.size() && phytomer->petiole_path_prescribed.at(petiole)) {
                    output_xml << "\t\t\t\t\t\t<prescribed_petiole_nodes>";
                    for (const vec3 &node: phytomer->petiole_vertices.at(petiole)) {
                        output_xml << " " << node.x << " " << node.y << " " << node.z;
                    }
                    output_xml << " </prescribed_petiole_nodes>" << std::endl;
                    output_xml << "\t\t\t\t\t\t<prescribed_petiole_radii>";
                    for (const float radius: phytomer->petiole_radii.at(petiole)) {
                        output_xml << " " << radius;
                    }
                    output_xml << " </prescribed_petiole_radii>" << std::endl;
                }

                if (phytomer->leaf_rotation.at(petiole).size() <= 1 || phytomer->leaf_size_max.at(petiole).empty()) { // not compound leaf
                    output_xml << "\t\t\t\t\t\t<leaflet_scale>" << 1.0 << "</leaflet_scale>" << std::endl;
                } else {
                    // A petiole carrying exactly two leaflets has a tip index of 0, so the lateral index was
                    // -1 and threw out of std::vector::at() while the file was being written.
                    int tip_ind = int(floor(float(phytomer->leaf_rotation.at(petiole).size() - 1) / 2.f));
                    int lateral_ind = std::min(std::max(0, tip_ind - 1), int(phytomer->leaf_size_max.at(petiole).size()) - 1);
                    float leaflet_size_max = max(phytomer->leaf_size_max.at(petiole));
                    float leaflet_scale = (leaflet_size_max > 0.f) ? phytomer->leaf_size_max.at(petiole).at(lateral_ind) / leaflet_size_max : 1.0f;
                    output_xml << "\t\t\t\t\t\t<leaflet_scale>" << leaflet_scale << "</leaflet_scale>" << std::endl;
                }
                output_xml << "\t\t\t\t\t\t<leaflet_offset>" << phytomer->phytomer_parameters.leaf.leaflet_offset.val() << "</leaflet_offset>" << std::endl;

                for (uint leaf = 0; leaf < phytomer->leaf_rotation.at(petiole).size(); leaf++) {
                    output_xml << "\t\t\t\t\t\t<leaf>" << std::endl;
                    output_xml << "\t\t\t\t\t\t\t<leaf_scale>" << phytomer->leaf_size_max.at(petiole).at(leaf) * phytomer->current_leaf_scale_factor.at(petiole) << "</leaf_scale>" << std::endl;
                    // Note: leaf_base is no longer written to XML - it is auto-calculated from the petiole geometry and leaflet_offset during XML reading
                    // output_xml << "\t\t\t\t\t\t\t<leaf_base>" << phytomer->leaf_bases.at(petiole).at(leaf).x << " " << phytomer->leaf_bases.at(petiole).at(leaf).y << " " << phytomer->leaf_bases.at(petiole).at(leaf).z << "</leaf_base>" <<
                    // std::endl;
                    output_xml << "\t\t\t\t\t\t\t<leaf_pitch>" << rad2deg(phytomer->leaf_rotation.at(petiole).at(leaf).pitch) << "</leaf_pitch>" << std::endl;
                    output_xml << "\t\t\t\t\t\t\t<leaf_yaw>" << rad2deg(phytomer->leaf_rotation.at(petiole).at(leaf).yaw) << "</leaf_yaw>" << std::endl;
                    output_xml << "\t\t\t\t\t\t\t<leaf_roll>" << rad2deg(phytomer->leaf_rotation.at(petiole).at(leaf).roll) << "</leaf_roll>" << std::endl;
                    // The leaflet's own offset from the leaf's angles (setPetioleLeafletAngleOffsets()), in degrees as pitch, yaw, roll. The angles above already hold it for every leaflet but the
                    // terminal, whose roll is its offset alone and is not in <leaf_roll>; and a later rebuild of the petiole needs all of them to turn the leaflets the same way again.
                    if (petiole < phytomer->leaflet_angle_offsets.size() && leaf < phytomer->leaflet_angle_offsets.at(petiole).size()) {
                        const vec3 &own = phytomer->leaflet_angle_offsets.at(petiole).at(leaf);
                        output_xml << "\t\t\t\t\t\t\t<leaflet_angle_offset>" << own.x << " " << own.y << " " << own.z << "</leaflet_angle_offset>" << std::endl;
                    }
                    // Which of the species' interchangeable leaf prototypes this blade is a copy of. The
                    // prototypes differ in shape, so without this the reader had to pick one at random and a
                    // reloaded plant was built from a different set of blades than the one that was saved.
                    if (petiole < phytomer->leaf_prototype_index.size() && leaf < phytomer->leaf_prototype_index.at(petiole).size()) {
                        output_xml << "\t\t\t\t\t\t\t<leaf_prototype>" << phytomer->leaf_prototype_index.at(petiole).at(leaf) << "</leaf_prototype>" << std::endl;
                    }
                    // A leaf reshaped in place (setPetioleLeafShape(), setPetioleLeafRoll()) no longer has its prototype's shape, so the shape it has is recorded and the reader reshapes the rebuilt leaf to it.
                    if (petiole < phytomer->leaf_objIDs.size() && leaf < phytomer->leaf_objIDs.at(petiole).size()) {
                        const auto shape_state = phytomer->leaf_shape_state.find(phytomer->leaf_objIDs.at(petiole).at(leaf));
                        if (shape_state != phytomer->leaf_shape_state.end() && shape_state->second.reshaped) {
                            const LeafShapeValues &shape = shape_state->second.shape;
                            output_xml << "\t\t\t\t\t\t\t<leaf_shape aspect_ratio=\"" << shape.aspect_ratio << "\" midrib_fold_fraction=\"" << shape.midrib_fold_fraction << "\" longitudinal_curvature=\"" << shape.longitudinal_curvature
                                       << "\" longitudinal_curvature_exponent=\"" << shape.longitudinal_curvature_exponent << "\" lateral_curvature=\"" << shape.lateral_curvature << "\" petiole_roll=\"" << shape.petiole_roll << "\" wave_period=\""
                                       << shape.wave_period << "\" wave_amplitude=\"" << shape.wave_amplitude << "\" roll_fraction=\"" << shape.roll_fraction << "\" sweep_curvature=\"" << shape.sweep_curvature << "\" subdivisions_y=\""
                                       << shape.subdivisions_y << "\"/>" << std::endl;
                        }
                    }
                    // Whether the blade droops, where that is not what the reader gives it by default: a copy of a cached prototype droops and a blade built afresh does not (see Phytomer::setLeafDroop()). For a
                    // blade laid along a midrib it is whether it drooped before, which clearLeafMidrib() restores.
                    if (phytomer->leaf_flexibility > 0.f && petiole < phytomer->leaf_objIDs.size() && leaf < phytomer->leaf_objIDs.at(petiole).size()) {
                        const auto shape_state = phytomer->leaf_shape_state.find(phytomer->leaf_objIDs.at(petiole).at(leaf));
                        const bool has_midrib = shape_state != phytomer->leaf_shape_state.end() && shape_state->second.has_midrib;
                        const bool droops = has_midrib ? shape_state->second.deformable_before_midrib : phytomer->doesLeafDroop(petiole, leaf);
                        const bool droops_by_default = petiole < phytomer->leaf_prototype_index.size() && leaf < phytomer->leaf_prototype_index.at(petiole).size() && phytomer->leaf_prototype_index.at(petiole).at(leaf) >= 0;
                        if (droops != droops_by_default) {
                            output_xml << "\t\t\t\t\t\t\t<leaf_droops>" << (droops ? 1 : 0) << "</leaf_droops>" << std::endl;
                        }
                    }
                    // A blade laid along a prescribed midrib (setLeafMidrib()): its stations and rolls in the leaf's own frame, so that the reader lays the rebuilt blade along them wherever the leaf ends up
                    if (petiole < phytomer->leaf_objIDs.size() && leaf < phytomer->leaf_objIDs.at(petiole).size()) {
                        const auto shape_state = phytomer->leaf_shape_state.find(phytomer->leaf_objIDs.at(petiole).at(leaf));
                        if (shape_state != phytomer->leaf_shape_state.end() && shape_state->second.has_midrib) {
                            // Written with enough digits to read back as the same floats, so that the blade is laid out again where it was
                            const std::streamsize previous_precision = output_xml.precision(std::numeric_limits<float>::max_digits10);
                            output_xml << "\t\t\t\t\t\t\t<leaf_midrib>";
                            for (const vec3 &station: shape_state->second.midrib_stations) {
                                output_xml << " " << station.x << " " << station.y << " " << station.z;
                            }
                            output_xml << " </leaf_midrib>" << std::endl;
                            output_xml << "\t\t\t\t\t\t\t<leaf_midrib_roll>";
                            if (shape_state->second.midrib_rolls.empty()) {
                                for (size_t station = 0; station < shape_state->second.midrib_stations.size(); station++) {
                                    output_xml << " 0";
                                }
                            } else {
                                for (const float roll: shape_state->second.midrib_rolls) {
                                    output_xml << " " << roll;
                                }
                            }
                            output_xml << " </leaf_midrib_roll>" << std::endl;
                            output_xml.precision(previous_precision);
                        }
                    }
                    // A leaf posed by setPetioleLeafGeometry() is placed and oriented from the caller's values rather than from the petiole, so its base and the fact that its pose was prescribed are recorded.
                    if (petiole < phytomer->leaf_pose_prescribed.size() && leaf < phytomer->leaf_pose_prescribed.at(petiole).size() && phytomer->leaf_pose_prescribed.at(petiole).at(leaf)) {
                        const vec3 &leaf_base = phytomer->leaf_bases.at(petiole).at(leaf);
                        output_xml << "\t\t\t\t\t\t\t<leaf_prescribed>1</leaf_prescribed>" << std::endl;
                        output_xml << "\t\t\t\t\t\t\t<leaf_base>" << leaf_base.x << " " << leaf_base.y << " " << leaf_base.z << "</leaf_base>" << std::endl;
                        // Where its stalk leaves the petiole, when it was placed with one of its own rather than built back along its blade's line.
                        const auto stalk_base = phytomer->leaf_stalk_base_placed.find(phytomer->leaf_objIDs.at(petiole).at(leaf));
                        if (stalk_base != phytomer->leaf_stalk_base_placed.end()) {
                            output_xml << "\t\t\t\t\t\t\t<leaf_stalk_base>" << stalk_base->second.x << " " << stalk_base->second.y << " " << stalk_base->second.z << "</leaf_stalk_base>" << std::endl;
                        }
                    }
                    output_xml << "\t\t\t\t\t\t</leaf>" << std::endl;
                }

                writeFloralBuds(phytomer, petiole);

                output_xml << "\t\t\t\t\t</petiole>" << std::endl;
            }

            // Phytomer::removeLeaf() takes a phytomer's petioles with its leaves, but keeps each petiole's centerline - which still orients
            // the next phytomer, child shoots and peduncles at this node - and its floral buds, so a pod on a node whose leaf was shed or
            // clipped at the ground stays on the plant. With no <petiole> to hold them, both are written in one <shed_petiole> node per
            // petiole index; the centerline as offsets from its base, since the base is re-derived from the internode tip on reading.
            if (phytomer->petiole_length.empty() && !phytomer->petiole_vertices.empty()) {
                for (uint petiole = 0; petiole < phytomer->petiole_vertices.size(); petiole++) {
                    output_xml << "\t\t\t\t\t<shed_petiole>" << std::endl;
                    const std::vector<vec3> &centerline = phytomer->petiole_vertices.at(petiole);
                    if (!centerline.empty()) {
                        output_xml << "\t\t\t\t\t\t<centerline_offsets>";
                        for (size_t node = 0; node < centerline.size(); node++) {
                            const vec3 offset = centerline.at(node) - centerline.front();
                            output_xml << offset.x << " " << offset.y << " " << offset.z;
                            if (node + 1 < centerline.size()) {
                                output_xml << ";";
                            }
                        }
                        output_xml << "</centerline_offsets>" << std::endl;
                    }
                    writeFloralBuds(phytomer, petiole);
                    output_xml << "\t\t\t\t\t</shed_petiole>" << std::endl;
                }
            }

            // floral_buds can hold entries past those of the phytomer's petioles: Shoot::addTerminalFloralBud() appends each terminal
            // bud as an entry of its own, and a phytomer with no petioles holds its axillary buds in an entry borne on the internode.
            // Neither has a petiole to be written under.
            const uint petiole_entry_count = static_cast<uint>(phytomer->petiole_length.empty() ? phytomer->petiole_vertices.size() : phytomer->petiole_length.size());
            for (uint entry = petiole_entry_count; entry < phytomer->floral_buds.size(); entry++) {
                output_xml << "\t\t\t\t\t<internode_floral_buds>" << std::endl;
                writeFloralBuds(phytomer, entry);
                output_xml << "\t\t\t\t\t</internode_floral_buds>" << std::endl;
            }

            output_xml << "\t\t\t\t</internode>" << std::endl;
            output_xml << "\t\t\t</phytomer>" << std::endl;

            phytomer_index++;
        }
        output_xml << "\t\t</shoot>" << std::endl;
    }
    output_xml << "\t</plant_instance>" << std::endl;
    output_xml << "</helios>" << std::endl;
    output_xml.close();
}

void PlantArchitecture::writeQSMCylinderFile(uint plantID, const std::string &filename) const {

    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::writeQSMCylinderFile): Plant ID " + std::to_string(plantID) + " does not exist.");
    }

    std::string output_file = filename;
    if (!validateOutputPath(output_file, {".txt", ".TXT"})) {
        helios_runtime_error("ERROR (PlantArchitecture::writeQSMCylinderFile): Could not open file " + filename + " for writing. Make sure the directory exists and is writable.");
    } else if (getFileName(output_file).empty()) {
        helios_runtime_error("ERROR (PlantArchitecture::writeQSMCylinderFile): The output file given was a directory. This argument should be the path to a file not to a directory.");
    }

    std::ofstream output_qsm(filename);

    if (!output_qsm.is_open()) {
        helios_runtime_error("ERROR (PlantArchitecture::writeQSMCylinderFile): Could not open file " + filename + " for writing. Make sure the directory exists and is writable.");
    }

    // Write header line
    output_qsm << "radius (m)\tlength (m)\tstart_point\taxis_direction\tparent\textension\tbranch\tbranch_order\tposition_in_branch\tmad\tSurfCov\tadded\tUnmodRadius (m)" << std::endl;

    const auto &plant = plant_instances.at(plantID);

    // Cylinder ID counter (row number = cylinder ID in TreeQSM format)
    uint cylinder_id = 1;

    // Maps to track relationships between shoots and cylinders
    std::map<int, std::vector<uint>> shoot_cylinder_ids; // shoot ID -> cylinder IDs
    std::map<int, uint> shoot_branch_id; // shoot ID -> branch ID
    std::map<int, uint> shoot_branch_order; // shoot ID -> branch order

    // Assign branch IDs and orders to shoots
    uint branch_id_counter = 1;
    for (const auto &shoot: plant.shoot_tree) {
        shoot_branch_id[shoot->ID] = branch_id_counter++;

        // Determine branch order based on parent
        if (shoot->parent_shoot_ID == -1) {
            // Base shoot is order 0 (trunk)
            shoot_branch_order[shoot->ID] = 0;
        } else {
            // Child shoot has order = parent order + 1
            shoot_branch_order[shoot->ID] = shoot_branch_order[shoot->parent_shoot_ID] + 1;
        }
    }

    // Process each shoot
    for (const auto &shoot: plant.shoot_tree) {

        // Get shoot properties
        uint branch_id = shoot_branch_id[shoot->ID];
        uint branch_order = shoot_branch_order[shoot->ID];
        uint position_in_branch = 1;
        // Track the last vertex position for vertex sharing between phytomers
        helios::vec3 last_vertex_position;
        bool has_last_vertex = false;

        // Process each phytomer in the shoot
        for (uint phytomer_idx = 0; phytomer_idx < shoot->phytomers.size(); phytomer_idx++) {

            const auto &vertices = shoot->shoot_internode_vertices[phytomer_idx];
            const auto &radii = shoot->shoot_internode_radii[phytomer_idx];

            // Handle vertex sharing for single-segment phytomer tubes
            if (vertices.size() == 1 && has_last_vertex) {
                // This phytomer has only one vertex - use the last vertex from previous phytomer as start
                helios::vec3 start = last_vertex_position;
                helios::vec3 current_end = vertices[0];
                float current_radius = radii[0];

                // Calculate initial length
                helios::vec3 axis = current_end - start;
                float length = axis.magnitude();

                axis = axis / length; // Normalize axis

                // Process this as a single cylinder
                // Determine parent cylinder ID
                uint parent_id = 0;
                if (cylinder_id > 1) {
                    parent_id = cylinder_id - 1; // Parent is previous cylinder
                }

                // Extension cylinder (next cylinder in same branch) - will be updated later if needed
                uint extension_id = 0;

                // Write cylinder data
                output_qsm << std::fixed << std::setprecision(4);
                output_qsm << current_radius << "\t";
                output_qsm << length << "\t";
                output_qsm << start.x << "\t" << start.y << "\t" << start.z << "\t";
                output_qsm << axis.x << "\t" << axis.y << "\t" << axis.z << "\t";
                output_qsm << parent_id << "\t";
                output_qsm << extension_id << "\t";
                output_qsm << branch_id << "\t";
                output_qsm << branch_order << "\t";
                output_qsm << position_in_branch << "\t";
                output_qsm << "0.0002" << "\t"; // mad (using default value)
                output_qsm << "1" << "\t"; // SurfCov (using default value)
                output_qsm << "0" << "\t"; // added flag
                output_qsm << current_radius << std::endl; // UnmodRadius

                // Store cylinder ID for this shoot
                shoot_cylinder_ids[shoot->ID].push_back(cylinder_id);

                cylinder_id++;
                position_in_branch++;

                // Update last vertex for next phytomer
                last_vertex_position = current_end;

            } else {
                // Normal processing for phytomers with multiple vertices
                for (int seg = 0; seg < vertices.size() - 1; seg++) {

                    // Start with the current segment
                    helios::vec3 start = vertices[seg];
                    helios::vec3 current_end = vertices[seg + 1];
                    float current_radius = radii[seg];

                    // Calculate initial length
                    helios::vec3 axis = current_end - start;
                    float length = axis.magnitude();

                    axis = axis / length; // Normalize axis

                    // Determine parent cylinder ID
                    uint parent_id = 0;
                    if (cylinder_id > 1) {
                        if (seg == 0 && phytomer_idx == 0 && shoot->parent_shoot_ID != -1) {
                            // First cylinder of child shoot - parent is last cylinder of connection point
                            // For simplicity, using previous cylinder as parent
                            parent_id = cylinder_id - 1;
                        } else if (seg == 0 && phytomer_idx > 0) {
                            // First segment of new phytomer - parent is last segment of previous phytomer
                            parent_id = cylinder_id - 1;
                        } else {
                            // Continuation within phytomer - parent is previous segment
                            parent_id = cylinder_id - 1;
                        }
                    }

                    // Extension cylinder (next cylinder in same branch) - will be updated later if needed
                    uint extension_id = 0;

                    // Write cylinder data
                    output_qsm << std::fixed << std::setprecision(4);
                    output_qsm << current_radius << "\t";
                    output_qsm << length << "\t";
                    output_qsm << start.x << "\t" << start.y << "\t" << start.z << "\t";
                    output_qsm << axis.x << "\t" << axis.y << "\t" << axis.z << "\t";
                    output_qsm << parent_id << "\t";
                    output_qsm << extension_id << "\t";
                    output_qsm << branch_id << "\t";
                    output_qsm << branch_order << "\t";
                    output_qsm << position_in_branch << "\t";
                    output_qsm << "0.0002" << "\t"; // mad (using default value)
                    output_qsm << "1" << "\t"; // SurfCov (using default value)
                    output_qsm << "0" << "\t"; // added flag
                    output_qsm << current_radius << std::endl; // UnmodRadius

                    // Store cylinder ID for this shoot
                    shoot_cylinder_ids[shoot->ID].push_back(cylinder_id);

                    cylinder_id++;
                    position_in_branch++;
                }

                // Update last vertex position for vertex sharing
                if (vertices.size() >= 2) {
                    last_vertex_position = vertices.back();
                    has_last_vertex = true;
                } else if (vertices.size() == 1) {
                    // This shouldn't happen in normal processing, but handle it for completeness
                    last_vertex_position = vertices[0];
                    has_last_vertex = true;
                }
            }
        }
    }

    output_qsm.close();
}

std::vector<uint> PlantArchitecture::readPlantStructureXML(const std::string &filename, bool quiet) {
    rejectStructuralOperationInCallback("readPlantStructureXML");
    StructuralOperationScope structural_operation_scope(this);

    if (!quiet) {
        std::cout << "Loading plant architecture XML file: " << filename << "..." << std::flush;
    }

    std::string fn = filename;
    std::string ext = getFileExtension(filename);
    if (ext != ".xml" && ext != ".XML") {
        helios_runtime_error("failed.\n File " + fn + " is not XML format.");
    }

    std::vector<uint> plantIDs;

    // Using "pugixml" parser.  See pugixml.org
    pugi::xml_document xmldoc;

    // Resolve file path using project-based resolution
    std::filesystem::path resolved_path = resolveProjectFile(filename);
    std::string resolved_filename = resolved_path.string();

    // load file
    pugi::xml_parse_result load_result = xmldoc.load_file(resolved_filename.c_str());

    // error checking
    if (!load_result) {
        helios_runtime_error("ERROR (Context::readPlantStructureXML): Could not parse " + std::string(filename) + ":\nError description: " + load_result.description());
    }

    pugi::xml_node helios = xmldoc.child("helios");

    pugi::xml_node node;
    std::string node_string;

    if (helios.empty()) {
        if (!quiet) {
            std::cout << "failed." << std::endl;
        }
        helios_runtime_error("ERROR (Context::readPlantStructureXML): XML file must have tag '<helios> ... </helios>' bounding all other tags.");
    }

    size_t phytomer_count = 0;

    std::map<int, int> shoot_ID_mapping;

    for (pugi::xml_node plant = helios.child("plant_instance"); plant; plant = plant.next_sibling("plant_instance")) {

        int plantID = std::stoi(plant.attribute("ID").value());

        // base position
        node_string = "base_position";
        vec3 base_position = parse_xml_tag_vec3(plant.child(node_string.c_str()), node_string, "PlantArchitecture::readPlantStructureXML");

        // plant age
        node_string = "plant_age";
        float plant_age = parse_xml_tag_float(plant.child(node_string.c_str()), node_string, "PlantArchitecture::readPlantStructureXML");

        plantID = addPlantInstance(base_position, plant_age);
        if (plant.child("plant_model")) { // before any organ is built, since their materials are named for the plant
            plant_instances.at(plantID).plant_name = helios::deblank(plant.child_value("plant_model"));
        }
        plantIDs.push_back(plantID);

        // Phenological thresholds are optional: files written before these tags existed must still load,
        // falling back to the PlantInstance defaults (which encode "no phenology scheduled"). Only apply
        // them when the full set is present, since setPlantPhenologicalThresholds() writes all of them at
        // once and a partial set has no meaningful interpretation.
        if (plant.child("dd_to_dormancy_break") && plant.child("dd_to_flower_initiation") && plant.child("dd_to_flower_opening") && plant.child("dd_to_fruit_set") && plant.child("dd_to_fruit_maturity") && plant.child("dd_to_dormancy")) {

            node_string = "dd_to_dormancy_break";
            float dd_to_dormancy_break = parse_xml_tag_float(plant.child(node_string.c_str()), node_string, "PlantArchitecture::readPlantStructureXML");

            node_string = "dd_to_flower_initiation";
            float dd_to_flower_initiation = parse_xml_tag_float(plant.child(node_string.c_str()), node_string, "PlantArchitecture::readPlantStructureXML");

            node_string = "dd_to_flower_opening";
            float dd_to_flower_opening = parse_xml_tag_float(plant.child(node_string.c_str()), node_string, "PlantArchitecture::readPlantStructureXML");

            node_string = "dd_to_fruit_set";
            float dd_to_fruit_set = parse_xml_tag_float(plant.child(node_string.c_str()), node_string, "PlantArchitecture::readPlantStructureXML");

            node_string = "dd_to_fruit_maturity";
            float dd_to_fruit_maturity = parse_xml_tag_float(plant.child(node_string.c_str()), node_string, "PlantArchitecture::readPlantStructureXML");

            node_string = "dd_to_dormancy";
            float dd_to_dormancy = parse_xml_tag_float(plant.child(node_string.c_str()), node_string, "PlantArchitecture::readPlantStructureXML");

            // max_leaf_lifespan and is_evergreen are independently optional so that a file carrying only the
            // six thresholds still restores them.
            float max_leaf_lifespan = plant_instances.at(plantID).max_leaf_lifespan;
            if (plant.child("max_leaf_lifespan")) {
                node_string = "max_leaf_lifespan";
                max_leaf_lifespan = parse_xml_tag_float(plant.child(node_string.c_str()), node_string, "PlantArchitecture::readPlantStructureXML");
            }

            bool is_evergreen = plant_instances.at(plantID).is_evergreen;
            if (plant.child("is_evergreen")) {
                node_string = "is_evergreen";
                is_evergreen = (parse_xml_tag_float(plant.child(node_string.c_str()), node_string, "PlantArchitecture::readPlantStructureXML") != 0.f);
            }

            setPlantPhenologicalThresholds(plantID, dd_to_dormancy_break, dd_to_flower_initiation, dd_to_flower_opening, dd_to_fruit_set, dd_to_fruit_maturity, dd_to_dormancy, max_leaf_lifespan, is_evergreen);
        }

        // Optional, and written only for a plant with a spread, so a file without these tags is a plant without one
        if (plant.child("budbreak_duration") || plant.child("flowering_duration") || plant.child("fruit_maturity_duration")) {
            float spread_durations[3] = {0.f, 0.f, 0.f};
            const char *spread_tags[3] = {"budbreak_duration", "flowering_duration", "fruit_maturity_duration"};
            for (int i = 0; i < 3; i++) {
                if (plant.child(spread_tags[i])) {
                    spread_durations[i] = parse_xml_tag_float(plant.child(spread_tags[i]), spread_tags[i], "PlantArchitecture::readPlantStructureXML");
                }
            }
            setPlantPhenologicalSpread(plantID, spread_durations[0], spread_durations[1], spread_durations[2]);
        }

        if (plant.child("minimum_leaf_texture_stage")) {
            node_string = "minimum_leaf_texture_stage";
            plant_instances.at(plantID).minimum_leaf_texture_stage = uint(parse_xml_tag_float(plant.child(node_string.c_str()), node_string, "PlantArchitecture::readPlantStructureXML"));
        }

        // Checked independently of the thresholds above, so that a file carrying only max_age still
        // restores it. Absent -- as in any file written before the tag existed -- the plant keeps the
        // PlantInstance default.
        if (plant.child("max_age")) {
            node_string = "max_age";
            setPlantMaxAge(plantID, parse_xml_tag_float(plant.child(node_string.c_str()), node_string, "PlantArchitecture::readPlantStructureXML"));
        }

        // Build parameters, read before any flower or fruit is rebuilt below since its prototype is built from them. Absent in files written before the tag existed, in which case the plant has none.
        // They are validated against the library model that declares them, as they would be by buildPlantInstanceFromLibrary().
        if (plant.child("build_parameter")) {
            std::map<std::string, BuildParameterDistribution> build_parameters;
            for (pugi::xml_node build_parameter = plant.child("build_parameter"); build_parameter; build_parameter = build_parameter.next_sibling("build_parameter")) {
                const std::string parameter_name = build_parameter.attribute("name").value();
                if (parameter_name.empty()) {
                    helios_runtime_error("ERROR (PlantArchitecture::readPlantStructureXML): A <build_parameter> tag of plant " + std::to_string(plantID) + " has no name attribute.");
                }
                node_string = "build_parameter";
                if (!build_parameter.attribute("distribution")) {
                    build_parameters.emplace(parameter_name, BuildParameterDistribution::constant(parse_xml_tag_float(build_parameter, node_string, "PlantArchitecture::readPlantStructureXML")));
                } else {
                    build_parameters.emplace(parameter_name, parseBuildParameterDistribution(build_parameter, "PlantArchitecture::readPlantStructureXML"));
                }
            }
            const std::string plant_model = plant.child("plant_model") ? helios::deblank(plant.child_value("plant_model")) : std::string();
            if (plant_builders.find(plant_model) == plant_builders.end()) {
                helios_runtime_error("ERROR (PlantArchitecture::readPlantStructureXML): Plant " + std::to_string(plantID) + " has <build_parameter> tags but " +
                                     (plant_model.empty() ? std::string("no <plant_model> tag") : "an unknown <plant_model> '" + plant_model + "'") + " naming the library model that declares them.");
            }
            PlantInstance &read_plant = plant_instances.at(plantID);
            read_plant.organ_build_parameters = validateBuildParameters(plant_model, build_parameters, "PlantArchitecture::readPlantStructureXML");
            read_plant.build_parameters.clear();
            for (const auto &[parameter_name, distribution]: build_parameters) {
                if (distribution.getType() == BuildParameterDistribution::Type::CONSTANT) {
                    read_plant.build_parameters.emplace(parameter_name, distribution.getParameters().front());
                } else if (read_plant.organ_build_parameters.find(parameter_name) == read_plant.organ_build_parameters.end()) {
                    // A structure parameter was sampled once for the plant when it was built, and is written as that value
                    helios_runtime_error("ERROR (PlantArchitecture::readPlantStructureXML): Build parameter '" + parameter_name + "' of plant " + std::to_string(plantID) +
                                         " is given a distribution, but it shapes the plant rather than its flowers and fruit, so it must be written as the single value the plant was built with.");
                }
            }
        }

        // Leaf inclination distribution the plant was being steered toward when it was written. Optional
        // exactly as max_age above, so a file written before the tag existed restores a plant that simply is
        // not tracking. The steering strength is not written -- it is not part of the distribution -- so the
        // plant resumes at the same default a library model would give it.
        if (plant.child("leaf_inclination_Beta_distribution")) {
            node_string = "leaf_inclination_Beta_distribution";
            const vec2 leaf_inclination_Beta = parse_xml_tag_vec2(plant.child(node_string.c_str()), node_string, "PlantArchitecture::readPlantStructureXML");
            enablePlantLeafElevationAngleDistributionTracking(plantID, leaf_inclination_Beta.x, leaf_inclination_Beta.y, library_leaf_angle_lambda_degrees);
        }

        int current_shoot_ID;

        for (pugi::xml_node shoot = plant.child("shoot"); shoot; shoot = shoot.next_sibling("shoot")) {

            int shootID = std::stoi(shoot.attribute("ID").value());
            bool base_shoot = true;

            // shoot type
            node_string = "shoot_type_label";
            std::string shoot_type_label = parse_xml_tag_string(shoot.child(node_string.c_str()), node_string, "PlantArchitecture::readPlantStructureXML");

            // parent shoot ID
            node_string = "parent_shoot_ID";
            int parent_shoot_ID = parse_xml_tag_int(shoot.child(node_string.c_str()), node_string, "PlantArchitecture::readPlantStructureXML");

            // Whether this shoot continues its parent's axis rather than branching off it. Optional: the
            // tag is written only for an appended shoot, and a file predating it describes a plant built
            // without one, so an absent tag means "lateral branch".
            const bool is_axis_continuation = !shoot.child("is_axis_continuation").empty();

            // Per-shoot growth state. All three tags are optional: they are written only where the shoot
            // departs from its type, and a file predating them describes a shoot that never did, so an
            // absent tag means "defer to the shoot type" rather than indicating a malformed file.
            std::string growth_shoot_type_label;
            if (pugi::xml_node growth_type_node = shoot.child("growth_shoot_type_label")) {
                growth_shoot_type_label = parse_xml_tag_string(growth_type_node, "growth_shoot_type_label", "PlantArchitecture::readPlantStructureXML");
            }
            int max_nodes_growth_cap = -1;
            if (pugi::xml_node cap_node = shoot.child("max_nodes_growth_cap")) {
                max_nodes_growth_cap = parse_xml_tag_int(cap_node, "max_nodes_growth_cap", "PlantArchitecture::readPlantStructureXML");
            }
            int max_nodes_per_season_growth_cap = -1;
            if (pugi::xml_node season_cap_node = shoot.child("max_nodes_per_season_growth_cap")) {
                max_nodes_per_season_growth_cap = parse_xml_tag_int(season_cap_node, "max_nodes_per_season_growth_cap", "PlantArchitecture::readPlantStructureXML");
            }
            float internode_radius_cap = -1.f;
            if (pugi::xml_node radius_cap_node = shoot.child("internode_radius_cap")) {
                internode_radius_cap = parse_xml_tag_float(radius_cap_node, "internode_radius_cap", "PlantArchitecture::readPlantStructureXML");
            }

            // Measured node positions, present only for a shoot built from prescribed geometry. Absent for
            // every other shoot, whose path is reconstructed from its base rotation and per-phytomer angles.
            std::vector<vec3> prescribed_internode_nodes;
            std::vector<float> prescribed_internode_radii;
            if (pugi::xml_node nodes_node = shoot.child("prescribed_internode_nodes")) {
                std::vector<float> node_values;
                std::istringstream nodes_stream(nodes_node.child_value());
                float value;
                while (nodes_stream >> value) {
                    node_values.push_back(value);
                }
                if (node_values.size() % 3 != 0) {
                    helios_runtime_error("ERROR (PlantArchitecture::readPlantStructureXML): <prescribed_internode_nodes> for shoot " + std::to_string(shootID) + " in '" + filename + "' contains " +
                                         std::to_string(node_values.size()) + " values, which is not a whole number of xyz positions.");
                }
                for (size_t v = 0; v + 2 < node_values.size(); v += 3) {
                    prescribed_internode_nodes.push_back(make_vec3(node_values.at(v), node_values.at(v + 1), node_values.at(v + 2)));
                }

                pugi::xml_node radii_node = shoot.child("prescribed_internode_radii");
                if (!radii_node) {
                    helios_runtime_error("ERROR (PlantArchitecture::readPlantStructureXML): Shoot " + std::to_string(shootID) + " in '" + filename +
                                         "' has <prescribed_internode_nodes> but no <prescribed_internode_radii>. Both are required to rebuild a prescribed shoot.");
                }
                std::istringstream radii_stream(radii_node.child_value());
                while (radii_stream >> value) {
                    prescribed_internode_radii.push_back(value);
                }
                if (prescribed_internode_radii.size() != prescribed_internode_nodes.size()) {
                    helios_runtime_error("ERROR (PlantArchitecture::readPlantStructureXML): Shoot " + std::to_string(shootID) + " in '" + filename + "' has " + std::to_string(prescribed_internode_nodes.size()) +
                                         " prescribed node positions but " + std::to_string(prescribed_internode_radii.size()) + " radii.");
                }
            }

            // parent node index
            node_string = "parent_node_index";
            int parent_node_index = parse_xml_tag_int(shoot.child(node_string.c_str()), node_string, "PlantArchitecture::readPlantStructureXML");

            // parent petiole index
            node_string = "parent_petiole_index";
            int parent_petiole_index = parse_xml_tag_int(shoot.child(node_string.c_str()), node_string, "PlantArchitecture::readPlantStructureXML");

            // base rotation
            node_string = "base_rotation";
            vec3 base_rot = parse_xml_tag_vec3(shoot.child(node_string.c_str()), node_string, "PlantArchitecture::readPlantStructureXML");
            AxisRotation base_rotation(deg2rad(base_rot.x), deg2rad(base_rot.y), deg2rad(base_rot.z));

            // Whether the horizontal heading this shoot set out on has been re-derived yet (see the internode reconstruction below)
            bool shoot_initial_heading_restored = false;

            uint phytomer_index_in_file = 0; // position of the <phytomer> node within this shoot
            for (pugi::xml_node phytomer = shoot.child("phytomer"); phytomer; phytomer = phytomer.next_sibling("phytomer"), phytomer_index_in_file++) {

                // Optional: files written before this tag existed leave the phytomer at age zero, as they did.
                float phytomer_age = 0.f;
                if (phytomer.child("phytomer_age")) {
                    phytomer_age = parse_xml_tag_float(phytomer.child("phytomer_age"), "phytomer_age", "PlantArchitecture::readPlantStructureXML");
                }

                // Optional: files written before this tag existed keep the compliance drawn when the phytomer is rebuilt.
                float leaf_flexibility = -1.f;
                if (phytomer.child("leaf_flexibility")) {
                    leaf_flexibility = parse_xml_tag_float(phytomer.child("leaf_flexibility"), "leaf_flexibility", "PlantArchitecture::readPlantStructureXML");
                }

                pugi::xml_node internode = phytomer.child("internode");

                // internode length
                node_string = "internode_length";
                float internode_length = parse_xml_tag_float(internode.child(node_string.c_str()), node_string, "PlantArchitecture::readPlantStructureXML");

                // internode radius
                node_string = "internode_radius";
                float internode_radius = parse_xml_tag_float(internode.child(node_string.c_str()), node_string, "PlantArchitecture::readPlantStructureXML");

                // internode pitch
                node_string = "internode_pitch";
                float internode_pitch = parse_xml_tag_float(internode.child(node_string.c_str()), node_string, "PlantArchitecture::readPlantStructureXML");

                // internode phyllotactic angle
                node_string = "internode_phyllotactic_angle";
                float internode_phyllotactic_angle = parse_xml_tag_float(internode.child(node_string.c_str()), node_string, "PlantArchitecture::readPlantStructureXML");

                // Read new parameters for reconstruction from parameters
                // internode_length_max
                float internode_length_max = internode_length; // default to current length
                node_string = "internode_length_max";
                if (internode.child(node_string.c_str())) {
                    internode_length_max = parse_xml_tag_float(internode.child(node_string.c_str()), node_string, "PlantArchitecture::readPlantStructureXML");
                }

                // internode_curvature_step. Absent from files written before it was saved; the step is then taken from the
                // maximum internode length further below, as it was for those files.
                float internode_curvature_step = -1.f;
                node_string = "internode_curvature_step";
                if (internode.child(node_string.c_str())) {
                    internode_curvature_step = parse_xml_tag_float(internode.child(node_string.c_str()), node_string, "PlantArchitecture::readPlantStructureXML");
                    if (internode_curvature_step < 0.f) {
                        helios_runtime_error("ERROR (PlantArchitecture::readPlantStructureXML): <internode_curvature_step> in '" + filename + "' is " + std::to_string(internode_curvature_step) +
                                             ", but it must not be negative. It is the arc length in meters that each segment of the internode was curved over, or zero for an internode that no curvature was applied to.");
                    }
                }

                // internode_length_segments
                uint internode_length_segments = 1; // default
                node_string = "internode_length_segments";
                if (internode.child(node_string.c_str())) {
                    internode_length_segments = (uint) parse_xml_tag_int(internode.child(node_string.c_str()), node_string, "PlantArchitecture::readPlantStructureXML");
                }

                // curvature_perturbations (semicolon-delimited)
                std::vector<float> curvature_perturbations;
                node_string = "curvature_perturbations";
                if (internode.child(node_string.c_str())) {
                    std::string perturbs_str = internode.child_value(node_string.c_str());
                    std::istringstream perturbs_stream(perturbs_str);
                    std::string pert_str;
                    while (std::getline(perturbs_stream, pert_str, ';')) {
                        curvature_perturbations.push_back(std::stof(pert_str));
                    }
                }

                // yaw_perturbations (semicolon-delimited)
                std::vector<float> yaw_perturbations;
                node_string = "yaw_perturbations";
                if (internode.child(node_string.c_str())) {
                    std::string yaw_perturbs_str = internode.child_value(node_string.c_str());
                    std::istringstream yaw_stream(yaw_perturbs_str);
                    std::string yaw_str;
                    while (std::getline(yaw_stream, yaw_str, ';')) {
                        yaw_perturbations.push_back(std::stof(yaw_str));
                    }
                }

                // azimuthal_restoring_angles (semicolon-delimited). Absent from files written before they were saved; the
                // angles are then recomputed further below.
                std::vector<float> azimuthal_restoring_angles;
                node_string = "azimuthal_restoring_angles";
                const bool azimuthal_restoring_angles_saved = internode.child(node_string.c_str());
                if (azimuthal_restoring_angles_saved) {
                    std::string restoring_str = internode.child_value(node_string.c_str());
                    std::istringstream restoring_stream(restoring_str);
                    std::string angle_str;
                    while (std::getline(restoring_stream, angle_str, ';')) {
                        azimuthal_restoring_angles.push_back(std::stof(angle_str));
                    }
                }

                // gravitropic_angles (semicolon-delimited). Absent from files written before they were saved; the angles
                // are then recomputed further below.
                std::vector<float> gravitropic_angles;
                node_string = "gravitropic_angles";
                const bool gravitropic_angles_saved = internode.child(node_string.c_str());
                if (gravitropic_angles_saved) {
                    std::string gravitropic_str = internode.child_value(node_string.c_str());
                    std::istringstream gravitropic_stream(gravitropic_str);
                    std::string angle_str;
                    while (std::getline(gravitropic_stream, angle_str, ';')) {
                        gravitropic_angles.push_back(std::stof(angle_str));
                    }
                }

                // Note: <internode_vertices> and <internode_radii> are neither written nor read. Internode
                // geometry is reconstructed from the saved parameters (length, radius, pitch,
                // phyllotactic_angle, length_max, length_segments) plus the saved stochastic state
                // (curvature_perturbations, yaw_perturbations, azimuthal_restoring_angles) and gravitropic turn
                // (gravitropic_angles), and the arc length the curvature was applied over (internode_curvature_step) further below.

                float petiole_length;
                float petiole_radius;
                float petiole_pitch;
                float petiole_curvature;
                float current_leaf_scale_factor_value;
                float current_petiole_scale_factor_value;
                float leaflet_scale;
                float leaflet_offset;
                std::vector<float> petiole_lengths; // actual length of each petiole within internode
                std::vector<float> petiole_radii_values; // actual radius of each petiole within internode
                std::vector<float> petiole_pitches; // pitch of each petiole within internode
                std::vector<float> petiole_curvatures; // curvature of each petiole within internode
                std::vector<vec3> petiole_base_positions; // actual base position of each petiole within internode
                std::vector<float> current_leaf_scale_factors; // scale factor of each petiole within internode
                std::vector<float> current_petiole_scale_factors; // elongation fraction of each petiole within internode
                std::vector<float> petiole_tapers; // taper value for each petiole
                bool leaf_is_sessile = false; // whether the phytomer's leaves have no petiole (see Phytomer::leaf_is_sessile)
                std::vector<bool> have_saved_petiole_axes_all; // whether the file recorded this petiole's axes
                std::vector<vec3> saved_petiole_axis_initial_all; // petiole axis before curvature, as built
                std::vector<vec3> saved_petiole_rotation_axis_all; // axis curvature is applied about, as built
                std::vector<uint> petiole_length_segments_all; // number of segments for each petiole
                std::vector<uint> petiole_radial_subdivisions_all; // radial subdivisions for each petiole
                std::vector<std::vector<vec3>> saved_leaf_bases_all_petioles; // saved leaf attachment positions for each petiole (if saved in XML)
                std::vector<std::vector<float>> leaf_scale; // first index is petiole within internode; second index is leaf within petiole
                std::vector<std::vector<float>> leaf_pitch;
                std::vector<std::vector<float>> leaf_yaw;
                std::vector<std::vector<float>> leaf_roll;
                std::vector<std::vector<vec3>> leaflet_angle_offset; // each leaflet's own (pitch, yaw, roll) offset in degrees; empty for a petiole whose file records none
                std::vector<std::vector<int>> leaf_prototype; // index of the unique leaf prototype each blade was copied from; -1 for a blade built from the prototype function; -2 when the file does not record it
                std::vector<std::vector<bool>> leaf_prescribed; // whether each leaf's pose was prescribed by setPetioleLeafGeometry()
                std::vector<std::vector<bool>> leaf_reshaped; // whether each leaf carries a <leaf_shape> it was reshaped to
                std::vector<std::vector<LeafShapeValues>> leaf_reshaped_shape; // the shape from <leaf_shape>; only the shape terms and subdivisions_y are meaningful
                std::vector<std::vector<vec3>> leaf_prescribed_base; // base position of each prescribed leaf
                std::vector<std::vector<bool>> leaf_stalk_placed; // whether each leaf's stalk was placed with a base of its own
                std::vector<std::vector<vec3>> leaf_stalk_base; // where such a stalk leaves the petiole
                std::vector<std::vector<int>> leaf_droops; // whether each blade droops from <leaf_droops>: 1 or 0, or -1 when the file leaves it at the reader's default
                std::vector<std::vector<std::vector<vec3>>> leaf_midrib_stations; // prescribed midrib stations of each blade in its own frame; empty for a blade with none
                std::vector<std::vector<std::vector<float>>> leaf_midrib_rolls; // twist at each prescribed midrib station
                std::vector<std::vector<vec3>> prescribed_petiole_nodes_all; // measured centerline of each petiole; empty for a generated petiole
                std::vector<std::vector<float>> prescribed_petiole_radii_all; // radius at each node of a measured centerline

                // Floral bud data structures
                struct FloralBudData {
                    int bud_state;
                    uint parent_index;
                    uint bud_index;
                    bool is_terminal;
                    float current_fruit_scale_factor;
                    std::vector<vec3> inflorescence_bases_saved; // saved attachment points on peduncle
                    std::vector<vec3> flower_positions; // saved flower/fruit center positions
                    std::vector<AxisRotation> flower_rotations; // pitch, yaw, roll for each flower/fruit
                    std::vector<float> flower_base_scales; // individual base scale for each flower/fruit
                    // Inflorescence parameters
                    float flower_offset = -1;
                    // Peduncle parameters (actual sampled values)
                    float peduncle_length = -1;
                    float peduncle_radius = -1;
                    float peduncle_pitch = 0;
                    float peduncle_roll = 0;
                    float peduncle_yaw = 0;
                    float peduncle_curvature = 0;
                    // Swing of the peduncle out of a branch (zero when absent)
                    vec3 peduncle_swing_axis = make_vec3(0, 0, 1);
                    float peduncle_swing_angle_deg = 0;
                    // Peduncle centerline held as placed (see FloralPlacement); empty for a grown peduncle
                    FloralPlacement peduncle_placement = FloralPlacement::GROWN;
                    std::vector<vec3> placed_peduncle_nodes;
                    std::vector<float> placed_peduncle_radii;
                    uint prescribed_flower_count = 0;
                    bool flower_sizes_prescribed = false;
                    // For each flower or fruit, whether it was placed from measurements, and where and how
                    std::vector<bool> flower_prescribed;
                    std::vector<vec3> prescribed_flower_bases;
                    std::vector<vec3> prescribed_flower_axes;
                    std::vector<vec3> prescribed_flower_normals;
                };
                std::vector<std::vector<FloralBudData>> floral_bud_data; // first index is petiole within internode; second index is bud within petiole
                auto readFloralBud = [](const pugi::xml_node &floral_bud) -> FloralBudData {
                    FloralBudData fbud_data;
                    std::string bud_node_string;

                    // Read bud state
                    bud_node_string = "bud_state";
                    fbud_data.bud_state = parse_xml_tag_int(floral_bud.child(bud_node_string.c_str()), bud_node_string, "PlantArchitecture::readPlantStructureXML");

                    // Read parent index
                    bud_node_string = "parent_index";
                    fbud_data.parent_index = parse_xml_tag_int(floral_bud.child(bud_node_string.c_str()), bud_node_string, "PlantArchitecture::readPlantStructureXML");

                    // Read bud index
                    bud_node_string = "bud_index";
                    fbud_data.bud_index = parse_xml_tag_int(floral_bud.child(bud_node_string.c_str()), bud_node_string, "PlantArchitecture::readPlantStructureXML");

                    // Read is_terminal
                    bud_node_string = "is_terminal";
                    int is_terminal = parse_xml_tag_int(floral_bud.child(bud_node_string.c_str()), bud_node_string, "PlantArchitecture::readPlantStructureXML");
                    fbud_data.is_terminal = (is_terminal != 0);

                    // Read current fruit scale factor
                    bud_node_string = "current_fruit_scale_factor";
                    fbud_data.current_fruit_scale_factor = parse_xml_tag_float(floral_bud.child(bud_node_string.c_str()), bud_node_string, "PlantArchitecture::readPlantStructureXML");

                    // Read peduncle parameters (if present)
                    pugi::xml_node peduncle = floral_bud.child("peduncle");
                    if (peduncle) {
                        bud_node_string = "length";
                        if (peduncle.child(bud_node_string.c_str())) {
                            fbud_data.peduncle_length = parse_xml_tag_float(peduncle.child(bud_node_string.c_str()), bud_node_string, "PlantArchitecture::readPlantStructureXML");
                        }
                        bud_node_string = "radius";
                        if (peduncle.child(bud_node_string.c_str())) {
                            fbud_data.peduncle_radius = parse_xml_tag_float(peduncle.child(bud_node_string.c_str()), bud_node_string, "PlantArchitecture::readPlantStructureXML");
                        }
                        bud_node_string = "pitch";
                        if (peduncle.child(bud_node_string.c_str())) {
                            fbud_data.peduncle_pitch = parse_xml_tag_float(peduncle.child(bud_node_string.c_str()), bud_node_string, "PlantArchitecture::readPlantStructureXML");
                        }
                        bud_node_string = "roll";
                        if (peduncle.child(bud_node_string.c_str())) {
                            fbud_data.peduncle_roll = parse_xml_tag_float(peduncle.child(bud_node_string.c_str()), bud_node_string, "PlantArchitecture::readPlantStructureXML");
                        }
                        // Absent from files written before the peduncle had a yaw, which built every peduncle in the leaf axil.
                        bud_node_string = "yaw";
                        if (peduncle.child(bud_node_string.c_str())) {
                            fbud_data.peduncle_yaw = parse_xml_tag_float(peduncle.child(bud_node_string.c_str()), bud_node_string, "PlantArchitecture::readPlantStructureXML");
                        }
                        bud_node_string = "curvature";
                        if (peduncle.child(bud_node_string.c_str())) {
                            fbud_data.peduncle_curvature = parse_xml_tag_float(peduncle.child(bud_node_string.c_str()), bud_node_string, "PlantArchitecture::readPlantStructureXML");
                        }
                    }

                    // Swing of the peduncle out of a branch; absent from files written without fruit-branch collision avoidance
                    pugi::xml_node swing_angle_node = floral_bud.child("peduncle_swing_angle");
                    if (swing_angle_node) {
                        fbud_data.peduncle_swing_angle_deg = parse_xml_tag_float(swing_angle_node, "peduncle_swing_angle", "PlantArchitecture::readPlantStructureXML");
                        pugi::xml_node swing_axis_node = floral_bud.child("peduncle_swing_axis");
                        if (!swing_axis_node) {
                            helios_runtime_error("ERROR (PlantArchitecture::readPlantStructureXML): A floral bud has a <peduncle_swing_angle> tag but no <peduncle_swing_axis> tag.");
                        }
                        fbud_data.peduncle_swing_axis = parse_xml_tag_vec3(swing_axis_node, "peduncle_swing_axis", "PlantArchitecture::readPlantStructureXML");
                    }

                    // A peduncle held as placed, with its nodes as they stood; absent for a grown peduncle
                    if (pugi::xml_node placement_node = floral_bud.child("peduncle_placement")) {
                        const std::string placement = placement_node.child_value();
                        if (placement.find("prescribed") != std::string::npos) {
                            fbud_data.peduncle_placement = FloralPlacement::PRESCRIBED;
                        } else if (placement.find("kept") != std::string::npos) {
                            fbud_data.peduncle_placement = FloralPlacement::KEPT;
                        } else {
                            helios_runtime_error("ERROR (PlantArchitecture::readPlantStructureXML): A <peduncle_placement> tag holds '" + placement + "', which must be 'prescribed' or 'kept'.");
                        }
                        pugi::xml_node nodes_node = floral_bud.child("placed_peduncle_nodes");
                        pugi::xml_node radii_node = floral_bud.child("placed_peduncle_radii");
                        if (!nodes_node || !radii_node) {
                            helios_runtime_error("ERROR (PlantArchitecture::readPlantStructureXML): A floral bud with a <peduncle_placement> tag is missing its <placed_peduncle_nodes> or <placed_peduncle_radii>.");
                        }
                        std::vector<float> node_values;
                        std::istringstream nodes_stream(nodes_node.child_value());
                        float value;
                        while (nodes_stream >> value) {
                            node_values.push_back(value);
                        }
                        if (node_values.size() % 3 != 0 || node_values.size() < 6) {
                            helios_runtime_error("ERROR (PlantArchitecture::readPlantStructureXML): A <placed_peduncle_nodes> tag holds " + std::to_string(node_values.size()) + " values, which must be at least two whole xyz positions.");
                        }
                        for (size_t v = 0; v + 2 < node_values.size(); v += 3) {
                            fbud_data.placed_peduncle_nodes.push_back(make_vec3(node_values.at(v), node_values.at(v + 1), node_values.at(v + 2)));
                        }
                        std::istringstream radii_stream(radii_node.child_value());
                        while (radii_stream >> value) {
                            fbud_data.placed_peduncle_radii.push_back(value);
                        }
                        if (fbud_data.placed_peduncle_radii.size() != fbud_data.placed_peduncle_nodes.size()) {
                            helios_runtime_error("ERROR (PlantArchitecture::readPlantStructureXML): A placed peduncle has " + std::to_string(fbud_data.placed_peduncle_nodes.size()) + " node positions but " +
                                                 std::to_string(fbud_data.placed_peduncle_radii.size()) + " radii.");
                        }
                    }
                    if (pugi::xml_node count_node = floral_bud.child("prescribed_flower_count")) {
                        fbud_data.prescribed_flower_count = static_cast<uint>(parse_xml_tag_int(count_node, "prescribed_flower_count", "PlantArchitecture::readPlantStructureXML"));
                    }
                    if (pugi::xml_node sizes_node = floral_bud.child("flower_sizes_prescribed")) {
                        fbud_data.flower_sizes_prescribed = parse_xml_tag_int(sizes_node, "flower_sizes_prescribed", "PlantArchitecture::readPlantStructureXML") != 0;
                    }

                    // Read inflorescence parameters and flower positions (if present)
                    pugi::xml_node inflorescence = floral_bud.child("inflorescence");
                    if (inflorescence) {
                        // Read inflorescence parameters
                        bud_node_string = "flower_offset";
                        if (inflorescence.child(bud_node_string.c_str())) {
                            fbud_data.flower_offset = parse_xml_tag_float(inflorescence.child(bud_node_string.c_str()), bud_node_string, "PlantArchitecture::readPlantStructureXML");
                        }

                        // Read individual flower/fruit data (base position and rotations)
                        for (pugi::xml_node flower = inflorescence.child("flower"); flower; flower = flower.next_sibling("flower")) {
                            // inflorescence_base (optional for backward compatibility - value is ignored, auto-calculated)
                            pugi::xml_node base_node = flower.child("inflorescence_base");
                            if (base_node) {
                                vec3 base = parse_xml_tag_vec3(base_node, "inflorescence_base", "PlantArchitecture::readPlantStructureXML");
                                fbud_data.inflorescence_bases_saved.push_back(base);
                            }

                            // Read pitch, yaw, roll, and azimuth
                            AxisRotation rotation;
                            pugi::xml_node pitch_node = flower.child("flower_pitch");
                            pugi::xml_node yaw_node = flower.child("flower_yaw");
                            pugi::xml_node roll_node = flower.child("flower_roll");
                            pugi::xml_node azimuth_node = flower.child("flower_azimuth");

                            if (pitch_node) {
                                rotation.pitch = parse_xml_tag_float(pitch_node, "flower_pitch", "PlantArchitecture::readPlantStructureXML");
                            } else {
                                rotation.pitch = 0;
                            }

                            if (yaw_node) {
                                rotation.yaw = parse_xml_tag_float(yaw_node, "flower_yaw", "PlantArchitecture::readPlantStructureXML");
                            } else {
                                rotation.yaw = 0;
                            }

                            if (roll_node) {
                                rotation.roll = parse_xml_tag_float(roll_node, "flower_roll", "PlantArchitecture::readPlantStructureXML");
                            } else {
                                rotation.roll = 0;
                            }

                            if (azimuth_node) {
                                rotation.azimuth = parse_xml_tag_float(azimuth_node, "flower_azimuth", "PlantArchitecture::readPlantStructureXML");
                            } else {
                                rotation.azimuth = 0;
                            }

                            // Absent from files written before gravity was applied as a final rotation: their saved pitch already includes it.
                            pugi::xml_node gravity_node = flower.child("flower_gravity_fraction");
                            if (gravity_node) {
                                rotation.gravity_fraction = parse_xml_tag_float(gravity_node, "flower_gravity_fraction", "PlantArchitecture::readPlantStructureXML");
                            }

                            // Tilt of the fruit out of a branch; absent from files written without fruit-branch collision avoidance
                            pugi::xml_node tilt_angle_node = flower.child("flower_contact_tilt_angle");
                            if (tilt_angle_node) {
                                rotation.contact_tilt_angle = deg2rad(parse_xml_tag_float(tilt_angle_node, "flower_contact_tilt_angle", "PlantArchitecture::readPlantStructureXML"));
                                pugi::xml_node tilt_axis_node = flower.child("flower_contact_tilt_axis");
                                if (!tilt_axis_node) {
                                    helios_runtime_error("ERROR (PlantArchitecture::readPlantStructureXML): A flower has a <flower_contact_tilt_angle> tag but no <flower_contact_tilt_axis> tag.");
                                }
                                rotation.contact_tilt_axis = parse_xml_tag_vec3(tilt_axis_node, "flower_contact_tilt_axis", "PlantArchitecture::readPlantStructureXML");
                            }

                            fbud_data.flower_rotations.push_back(rotation);

                            // A flower or fruit placed from measurements; absent for one placed by the model
                            pugi::xml_node prescribed_base_node = flower.child("prescribed_flower_base");
                            fbud_data.flower_prescribed.push_back(bool(prescribed_base_node));
                            if (prescribed_base_node) {
                                pugi::xml_node prescribed_axis_node = flower.child("prescribed_flower_axis");
                                pugi::xml_node prescribed_normal_node = flower.child("prescribed_flower_normal");
                                if (!prescribed_axis_node || !prescribed_normal_node) {
                                    helios_runtime_error("ERROR (PlantArchitecture::readPlantStructureXML): A flower with a <prescribed_flower_base> tag is missing its <prescribed_flower_axis> or <prescribed_flower_normal>.");
                                }
                                fbud_data.prescribed_flower_bases.push_back(parse_xml_tag_vec3(prescribed_base_node, "prescribed_flower_base", "PlantArchitecture::readPlantStructureXML"));
                                fbud_data.prescribed_flower_axes.push_back(parse_xml_tag_vec3(prescribed_axis_node, "prescribed_flower_axis", "PlantArchitecture::readPlantStructureXML"));
                                fbud_data.prescribed_flower_normals.push_back(parse_xml_tag_vec3(prescribed_normal_node, "prescribed_flower_normal", "PlantArchitecture::readPlantStructureXML"));
                                const vec3 &prescribed_axis = fbud_data.prescribed_flower_axes.back();
                                const vec3 &prescribed_normal = fbud_data.prescribed_flower_normals.back();
                                if (prescribed_axis.magnitude() < 1e-6f || prescribed_normal.magnitude() < 1e-6f || cross(normalize(prescribed_axis), normalize(prescribed_normal)).magnitude() < 1e-3f) {
                                    helios_runtime_error("ERROR (PlantArchitecture::readPlantStructureXML): A flower's <prescribed_flower_axis> and <prescribed_flower_normal> must be two non-zero directions that are not parallel.");
                                }
                            } else {
                                fbud_data.prescribed_flower_bases.push_back(make_vec3(0, 0, 0));
                                fbud_data.prescribed_flower_axes.push_back(make_vec3(1, 0, 0));
                                fbud_data.prescribed_flower_normals.push_back(make_vec3(0, 0, 1));
                            }

                            // Read individual base scale for this flower/fruit
                            pugi::xml_node scale_node = flower.child("flower_base_scale");
                            if (scale_node) {
                                float base_scale = parse_xml_tag_float(scale_node, "flower_base_scale", "PlantArchitecture::readPlantStructureXML");
                                fbud_data.flower_base_scales.push_back(base_scale);
                            } else {
                                // For backward compatibility with old XML files, use -1 to indicate not set
                                fbud_data.flower_base_scales.push_back(-1.0f);
                            }
                        }
                    }

                    return fbud_data;
                };

                for (pugi::xml_node petiole = internode.child("petiole"); petiole; petiole = petiole.next_sibling("petiole")) {

                    // petiole length
                    node_string = "petiole_length";
                    petiole_length = parse_xml_tag_float(petiole.child(node_string.c_str()), node_string, "PlantArchitecture::readPlantStructureXML");

                    // petiole radius
                    node_string = "petiole_radius";
                    petiole_radius = parse_xml_tag_float(petiole.child(node_string.c_str()), node_string, "PlantArchitecture::readPlantStructureXML");

                    // petiole pitch
                    node_string = "petiole_pitch";
                    petiole_pitch = parse_xml_tag_float(petiole.child(node_string.c_str()), node_string, "PlantArchitecture::readPlantStructureXML");

                    // petiole curvature
                    node_string = "petiole_curvature";
                    petiole_curvature = parse_xml_tag_float(petiole.child(node_string.c_str()), node_string, "PlantArchitecture::readPlantStructureXML");

                    // leaves without a petiole (optional; absent for a leaf on a petiole and in files written before the tag existed)
                    if (petiole.child("leaf_is_sessile")) {
                        node_string = "leaf_is_sessile";
                        leaf_is_sessile = parse_xml_tag_int(petiole.child(node_string.c_str()), node_string, "PlantArchitecture::readPlantStructureXML") != 0;
                    }

                    // petiole base position (optional for backward compatibility)
                    vec3 petiole_base_pos = nullorigin;
                    node_string = "petiole_base_position";
                    if (petiole.child(node_string.c_str())) {
                        petiole_base_pos = parse_xml_tag_vec3(petiole.child(node_string.c_str()), node_string, "PlantArchitecture::readPlantStructureXML");
                    }

                    // current leaf scale factor
                    node_string = "current_leaf_scale_factor";
                    current_leaf_scale_factor_value = parse_xml_tag_float(petiole.child(node_string.c_str()), node_string, "PlantArchitecture::readPlantStructureXML");

                    // How far the petiole itself has elongated. Optional: a file written before the petiole was given a
                    // growth fraction of its own was written by a version that moved the petiole with the leaf, so the
                    // leaf's fraction is that file's petiole fraction.
                    node_string = "current_petiole_scale_factor";
                    if (petiole.child(node_string.c_str())) {
                        current_petiole_scale_factor_value = parse_xml_tag_float(petiole.child(node_string.c_str()), node_string, "PlantArchitecture::readPlantStructureXML");
                    } else {
                        current_petiole_scale_factor_value = current_leaf_scale_factor_value;
                    }

                    // petiole taper
                    node_string = "petiole_taper";
                    float petiole_taper = parse_xml_tag_float(petiole.child(node_string.c_str()), node_string, "PlantArchitecture::readPlantStructureXML");

                    // petiole length segments
                    node_string = "petiole_length_segments";
                    uint length_segments = (uint) parse_xml_tag_int(petiole.child(node_string.c_str()), node_string, "PlantArchitecture::readPlantStructureXML");

                    // petiole radial subdivisions
                    node_string = "petiole_radial_subdivisions";
                    uint radial_subdivisions = (uint) parse_xml_tag_int(petiole.child(node_string.c_str()), node_string, "PlantArchitecture::readPlantStructureXML");

                    // leaflet scale factor
                    node_string = "leaflet_scale";
                    leaflet_scale = parse_xml_tag_float(petiole.child(node_string.c_str()), node_string, "PlantArchitecture::readPlantStructureXML");

                    // leaflet offset (optional for backward compatibility with old XML files)
                    node_string = "leaflet_offset";
                    if (petiole.child(node_string.c_str())) {
                        leaflet_offset = parse_xml_tag_float(petiole.child(node_string.c_str()), node_string, "PlantArchitecture::readPlantStructureXML");
                    } else {
                        leaflet_offset = 0.f; // Default for backward compatibility
                    }

                    // The axes the petiole was built from. Optional: files written before these were recorded
                    // fall back to re-deriving them, which is what the reader did for every file.
                    bool have_saved_petiole_axes = false;
                    vec3 saved_petiole_axis_initial(0, 0, 0);
                    vec3 saved_petiole_rotation_axis(0, 0, 0);
                    if (petiole.child("petiole_axis_initial") && petiole.child("petiole_rotation_axis")) {
                        std::istringstream axis_stream(petiole.child("petiole_axis_initial").child_value());
                        std::istringstream rotation_stream(petiole.child("petiole_rotation_axis").child_value());
                        if ((axis_stream >> saved_petiole_axis_initial.x >> saved_petiole_axis_initial.y >> saved_petiole_axis_initial.z) &&
                            (rotation_stream >> saved_petiole_rotation_axis.x >> saved_petiole_rotation_axis.y >> saved_petiole_rotation_axis.z)) {
                            // A zero vector is not a direction, so a file carrying one is treated as not
                            // carrying the axes at all rather than being used to build degenerate geometry.
                            have_saved_petiole_axes = (saved_petiole_axis_initial.magnitude() > 1e-6f && saved_petiole_rotation_axis.magnitude() > 1e-6f);
                        }
                    }

                    // A measured centerline, present only for a petiole set by setPetioleNodePositions(). It cannot be rebuilt from the length, pitch and curvature above.
                    std::vector<vec3> prescribed_petiole_nodes;
                    std::vector<float> prescribed_petiole_radii;
                    if (pugi::xml_node nodes_node = petiole.child("prescribed_petiole_nodes")) {
                        std::vector<float> node_values;
                        std::istringstream nodes_stream(nodes_node.child_value());
                        float value;
                        while (nodes_stream >> value) {
                            node_values.push_back(value);
                        }
                        pugi::xml_node radii_node = petiole.child("prescribed_petiole_radii");
                        if (node_values.size() % 3 != 0 || !radii_node) {
                            helios_runtime_error("ERROR (PlantArchitecture::readPlantStructureXML): A <prescribed_petiole_nodes> in '" + filename + "' holds " + std::to_string(node_values.size()) +
                                                 " values, which must be a whole number of xyz positions accompanied by <prescribed_petiole_radii>.");
                        }
                        for (size_t v = 0; v + 2 < node_values.size(); v += 3) {
                            prescribed_petiole_nodes.push_back(make_vec3(node_values.at(v), node_values.at(v + 1), node_values.at(v + 2)));
                        }
                        std::istringstream radii_stream(radii_node.child_value());
                        while (radii_stream >> value) {
                            prescribed_petiole_radii.push_back(value);
                        }
                        if (prescribed_petiole_radii.size() != prescribed_petiole_nodes.size()) {
                            helios_runtime_error("ERROR (PlantArchitecture::readPlantStructureXML): A prescribed petiole in '" + filename + "' has " + std::to_string(prescribed_petiole_nodes.size()) + " node positions but " +
                                                 std::to_string(prescribed_petiole_radii.size()) + " radii.");
                        }
                    }
                    prescribed_petiole_nodes_all.push_back(prescribed_petiole_nodes);
                    prescribed_petiole_radii_all.push_back(prescribed_petiole_radii);

                    // Store petiole properties in vectors
                    have_saved_petiole_axes_all.push_back(have_saved_petiole_axes);
                    saved_petiole_axis_initial_all.push_back(saved_petiole_axis_initial);
                    saved_petiole_rotation_axis_all.push_back(saved_petiole_rotation_axis);
                    petiole_lengths.push_back(petiole_length);
                    petiole_radii_values.push_back(petiole_radius);
                    petiole_pitches.push_back(petiole_pitch);
                    petiole_curvatures.push_back(petiole_curvature);
                    current_leaf_scale_factors.push_back(current_leaf_scale_factor_value);
                    current_petiole_scale_factors.push_back(current_petiole_scale_factor_value);
                    petiole_base_positions.push_back(petiole_base_pos);
                    petiole_tapers.push_back(petiole_taper);
                    petiole_length_segments_all.push_back(length_segments);
                    petiole_radial_subdivisions_all.push_back(radial_subdivisions);

                    leaf_scale.resize(leaf_scale.size() + 1);
                    leaf_pitch.resize(leaf_pitch.size() + 1);
                    leaf_yaw.resize(leaf_yaw.size() + 1);
                    leaf_roll.resize(leaf_roll.size() + 1);
                    leaflet_angle_offset.resize(leaflet_angle_offset.size() + 1);
                    leaf_prototype.resize(leaf_prototype.size() + 1);
                    leaf_prescribed.resize(leaf_prescribed.size() + 1);
                    leaf_prescribed_base.resize(leaf_prescribed_base.size() + 1);
                    leaf_stalk_placed.resize(leaf_stalk_placed.size() + 1);
                    leaf_stalk_base.resize(leaf_stalk_base.size() + 1);
                    leaf_reshaped.resize(leaf_reshaped.size() + 1);
                    leaf_reshaped_shape.resize(leaf_reshaped_shape.size() + 1);
                    leaf_droops.resize(leaf_droops.size() + 1);
                    leaf_midrib_stations.resize(leaf_midrib_stations.size() + 1);
                    leaf_midrib_rolls.resize(leaf_midrib_rolls.size() + 1);
                    floral_bud_data.resize(floral_bud_data.size() + 1); // Always resize to stay in sync with leaf vectors

                    std::vector<vec3> saved_leaf_bases; // Saved leaf attachment positions

                    for (pugi::xml_node leaf = petiole.child("leaf"); leaf; leaf = leaf.next_sibling("leaf")) {

                        // leaf scale factor
                        node_string = "leaf_scale";
                        leaf_scale.back().push_back(parse_xml_tag_float(leaf.child(node_string.c_str()), node_string, "PlantArchitecture::readPlantStructureXML"));

                        // leaf base position (optional for backward compatibility - value is ignored, auto-calculated below)
                        node_string = "leaf_base";
                        if (leaf.child(node_string.c_str())) {
                            std::string base_str = leaf.child_value(node_string.c_str());
                            std::istringstream base_stream(base_str);
                            float x, y, z;
                            if (base_stream >> x >> y >> z) {
                                saved_leaf_bases.push_back(make_vec3(x, y, z));
                            }
                        }

                        // leaf pitch
                        node_string = "leaf_pitch";
                        leaf_pitch.back().push_back(parse_xml_tag_float(leaf.child(node_string.c_str()), node_string, "PlantArchitecture::readPlantStructureXML"));

                        // leaf yaw
                        node_string = "leaf_yaw";
                        leaf_yaw.back().push_back(parse_xml_tag_float(leaf.child(node_string.c_str()), node_string, "PlantArchitecture::readPlantStructureXML"));

                        // leaf roll
                        node_string = "leaf_roll";
                        leaf_roll.back().push_back(parse_xml_tag_float(leaf.child(node_string.c_str()), node_string, "PlantArchitecture::readPlantStructureXML"));

                        // The leaflet's own angle offsets. Optional: absent for a leaf given none and in files written before they were recorded.
                        node_string = "leaflet_angle_offset";
                        if (leaf.child(node_string.c_str())) {
                            leaflet_angle_offset.back().push_back(parse_xml_tag_vec3(leaf.child(node_string.c_str()), node_string, "PlantArchitecture::readPlantStructureXML"));
                        }

                        // Which unique leaf prototype this blade is a copy of. Optional: files written before
                        // this tag existed do not record it, and such a leaf is assigned a prototype at random
                        // as it always was.
                        node_string = "leaf_prototype";
                        if (leaf.child(node_string.c_str())) {
                            leaf_prototype.back().push_back(parse_xml_tag_int(leaf.child(node_string.c_str()), node_string, "PlantArchitecture::readPlantStructureXML"));
                        } else {
                            leaf_prototype.back().push_back(-2);
                        }

                        // Whether the leaf's pose was prescribed, and where its base was placed. Optional: absent for a generated leaf and in files written before prescribed poses were recorded.
                        bool prescribed_pose = false;
                        vec3 prescribed_base(0, 0, 0);
                        node_string = "leaf_prescribed";
                        if (leaf.child(node_string.c_str())) {
                            prescribed_pose = parse_xml_tag_int(leaf.child(node_string.c_str()), node_string, "PlantArchitecture::readPlantStructureXML") != 0;
                        }
                        if (prescribed_pose) {
                            node_string = "leaf_base";
                            if (!leaf.child(node_string.c_str())) {
                                helios_runtime_error("ERROR (PlantArchitecture::readPlantStructureXML): A leaf in '" + filename + "' is marked <leaf_prescribed> but has no <leaf_base>, so it cannot be placed.");
                            }
                            prescribed_base = parse_xml_tag_vec3(leaf.child(node_string.c_str()), node_string, "PlantArchitecture::readPlantStructureXML");
                        }
                        leaf_prescribed.back().push_back(prescribed_pose);
                        leaf_prescribed_base.back().push_back(prescribed_base);
                        // Where a placed leaf's own stalk leaves the petiole. Optional: absent for a stalk built along its blade's line and in files written before stalks could be placed.
                        node_string = "leaf_stalk_base";
                        const bool stalk_placed = prescribed_pose && leaf.child(node_string.c_str());
                        leaf_stalk_placed.back().push_back(stalk_placed);
                        leaf_stalk_base.back().push_back(stalk_placed ? parse_xml_tag_vec3(leaf.child(node_string.c_str()), node_string, "PlantArchitecture::readPlantStructureXML") : make_vec3(0, 0, 0));

                        // The shape of a leaf reshaped in place. Optional: absent for a leaf that kept its prototype's shape and in files written before reshaping was recorded.
                        LeafShapeValues reshaped_shape;
                        const pugi::xml_node shape_node = leaf.child("leaf_shape");
                        if (shape_node) {
                            auto shapeAttribute = [&](const char *name) {
                                const pugi::xml_attribute attribute = shape_node.attribute(name);
                                if (!attribute) {
                                    helios_runtime_error("ERROR (PlantArchitecture::readPlantStructureXML): A <leaf_shape> in '" + filename + "' has no '" + std::string(name) + "' attribute.");
                                }
                                return attribute.as_float();
                            };
                            reshaped_shape.aspect_ratio = shapeAttribute("aspect_ratio");
                            reshaped_shape.midrib_fold_fraction = shapeAttribute("midrib_fold_fraction");
                            reshaped_shape.longitudinal_curvature = shapeAttribute("longitudinal_curvature");
                            reshaped_shape.longitudinal_curvature_exponent = shapeAttribute("longitudinal_curvature_exponent");
                            reshaped_shape.lateral_curvature = shapeAttribute("lateral_curvature");
                            reshaped_shape.petiole_roll = shapeAttribute("petiole_roll");
                            reshaped_shape.wave_period = shapeAttribute("wave_period");
                            reshaped_shape.wave_amplitude = shapeAttribute("wave_amplitude");
                            reshaped_shape.roll_fraction = shapeAttribute("roll_fraction");
                            // Optional: absent from files written before blades could be swept, whose blades are unswept
                            if (shape_node.attribute("sweep_curvature")) {
                                reshaped_shape.sweep_curvature = shapeAttribute("sweep_curvature");
                            }
                            reshaped_shape.subdivisions_y = uint(shapeAttribute("subdivisions_y"));
                        }
                        leaf_reshaped.back().push_back(bool(shape_node));
                        leaf_reshaped_shape.back().push_back(reshaped_shape);

                        // Whether the blade droops, and the midrib it is laid along. Optional: absent for a blade left as the reader builds it and in files written before these were recorded.
                        int droops = -1;
                        node_string = "leaf_droops";
                        if (leaf.child(node_string.c_str())) {
                            droops = parse_xml_tag_int(leaf.child(node_string.c_str()), node_string, "PlantArchitecture::readPlantStructureXML") != 0 ? 1 : 0;
                        }
                        leaf_droops.back().push_back(droops);
                        std::vector<vec3> midrib_stations;
                        std::vector<float> midrib_rolls;
                        if (const pugi::xml_node midrib_node = leaf.child("leaf_midrib")) {
                            std::vector<float> values;
                            std::istringstream midrib_stream(midrib_node.child_value());
                            float value;
                            while (midrib_stream >> value) {
                                values.push_back(value);
                            }
                            if (values.size() < 6 || values.size() % 3 != 0) {
                                helios_runtime_error("ERROR (PlantArchitecture::readPlantStructureXML): A <leaf_midrib> in '" + filename + "' does not hold at least two points of three coordinates each.");
                            }
                            for (size_t v = 0; v < values.size(); v += 3) {
                                midrib_stations.push_back(make_vec3(values.at(v), values.at(v + 1), values.at(v + 2)));
                            }
                            const pugi::xml_node roll_node = leaf.child("leaf_midrib_roll");
                            if (!roll_node) {
                                helios_runtime_error("ERROR (PlantArchitecture::readPlantStructureXML): A leaf in '" + filename + "' has a <leaf_midrib> but no <leaf_midrib_roll>.");
                            }
                            std::istringstream roll_stream(roll_node.child_value());
                            while (roll_stream >> value) {
                                midrib_rolls.push_back(value);
                            }
                            if (midrib_rolls.size() != midrib_stations.size()) {
                                helios_runtime_error("ERROR (PlantArchitecture::readPlantStructureXML): A <leaf_midrib_roll> in '" + filename + "' has " + std::to_string(midrib_rolls.size()) + " rolls for " +
                                                     std::to_string(midrib_stations.size()) + " midrib stations.");
                            }
                        }
                        leaf_midrib_stations.back().push_back(midrib_stations);
                        leaf_midrib_rolls.back().push_back(midrib_rolls);
                    }

                    // Store saved_leaf_bases for this petiole
                    saved_leaf_bases_all_petioles.push_back(saved_leaf_bases);

                    // Read floral buds (if present)
                    for (pugi::xml_node floral_bud = petiole.child("floral_bud"); floral_bud; floral_bud = floral_bud.next_sibling("floral_bud")) {
                        floral_bud_data.back().push_back(readFloralBud(floral_bud));
                    }
                } // petioles

                // A phytomer whose leaves were removed (Phytomer::removeLeaf()) has no petioles left, but keeps each petiole's centerline and the
                // floral buds - and any fruit - its petioles subtended. writePlantStructureXML() records both in one <shed_petiole> node per
                // petiole index, the centerline as offsets from its base.
                std::vector<std::vector<vec3>> shed_petiole_centerline_offsets;
                for (pugi::xml_node shed_petiole = internode.child("shed_petiole"); shed_petiole; shed_petiole = shed_petiole.next_sibling("shed_petiole")) {
                    if (!petiole_lengths.empty()) {
                        helios_runtime_error("ERROR (PlantArchitecture::readPlantStructureXML): A phytomer of shoot " + std::to_string(shootID) + " in '" + filename +
                                             "' has both <petiole> and <shed_petiole> nodes. <shed_petiole> is only written for a phytomer whose leaves and petioles were all removed, so the file is inconsistent.");
                    }
                    std::vector<vec3> centerline_offsets;
                    if (shed_petiole.child("centerline_offsets")) {
                        std::string offsets_string = shed_petiole.child("centerline_offsets").child_value();
                        std::replace(offsets_string.begin(), offsets_string.end(), ';', ' ');
                        std::istringstream offsets_stream(offsets_string);
                        vec3 offset;
                        while (offsets_stream >> offset.x) {
                            if (!(offsets_stream >> offset.y >> offset.z)) {
                                helios_runtime_error("ERROR (PlantArchitecture::readPlantStructureXML): <centerline_offsets> of a <shed_petiole> of shoot " + std::to_string(shootID) + " in '" + filename +
                                                     "' is not a list of x y z triples separated by ';'.");
                            }
                            centerline_offsets.push_back(offset);
                        }
                        if (!offsets_stream.eof()) {
                            helios_runtime_error("ERROR (PlantArchitecture::readPlantStructureXML): <centerline_offsets> of a <shed_petiole> of shoot " + std::to_string(shootID) + " in '" + filename + "' contains a value that is not a number.");
                        }
                    }
                    shed_petiole_centerline_offsets.push_back(centerline_offsets);
                    floral_bud_data.emplace_back();
                    for (pugi::xml_node floral_bud = shed_petiole.child("floral_bud"); floral_bud; floral_bud = floral_bud.next_sibling("floral_bud")) {
                        floral_bud_data.back().push_back(readFloralBud(floral_bud));
                    }
                }

                // Floral buds with no petiole - the shoot's terminal buds, and the axillary buds of a phytomer that has no petioles - follow
                // the entries of the petioles, one <internode_floral_buds> node per entry.
                const size_t petiole_floral_bud_entries = floral_bud_data.size();
                size_t terminal_floral_bud_count = 0;
                for (pugi::xml_node internode_buds = internode.child("internode_floral_buds"); internode_buds; internode_buds = internode_buds.next_sibling("internode_floral_buds")) {
                    floral_bud_data.emplace_back();
                    for (pugi::xml_node floral_bud = internode_buds.child("floral_bud"); floral_bud; floral_bud = floral_bud.next_sibling("floral_bud")) {
                        floral_bud_data.back().push_back(readFloralBud(floral_bud));
                        if (floral_bud_data.back().back().is_terminal) {
                            terminal_floral_bud_count++;
                        }
                    }
                }

                if (shoot_types.find(shoot_type_label) == shoot_types.end()) {
                    helios_runtime_error("ERROR (PlantArchitecture::readPlantStructureXML): Shoot type " + shoot_type_label + " not found in shoot types.");
                }


                ShootParameters shoot_parameters = getCurrentShootParameters(shoot_type_label);

                shoot_parameters.phytomer_parameters.phytomer_creation_function = nullptr;

                shoot_parameters.phytomer_parameters.internode.pitch = internode_pitch;
                shoot_parameters.phytomer_parameters.internode.phyllotactic_angle = internode_phyllotactic_angle;
                // The reconstruction loop below builds internode_length_segments+1 vertices, and the internode
                // Tube is sized from phytomer_parameters.internode.length_segments. Both must use the saved
                // value or the flattened node array and the Tube disagree. This copy covers the
                // appendPhytomerToShoot() path, which honors the parameters passed by the caller.
                shoot_parameters.phytomer_parameters.internode.length_segments = internode_length_segments;

                // The petiole scalars are only set when the phytomer has a <petiole> node. A phytomer whose leaves
                // were removed (Phytomer::removeLeaf(), e.g. by pruneGroundCollisions()) is written without one, and
                // these were then left uninitialized and used to build the phytomer's petioles.
                if (!petiole_lengths.empty()) {
                    shoot_parameters.phytomer_parameters.petiole.length = petiole_length;
                    shoot_parameters.phytomer_parameters.petiole.radius = petiole_radius;
                    shoot_parameters.phytomer_parameters.petiole.pitch = petiole_pitch;
                    shoot_parameters.phytomer_parameters.petiole.curvature = petiole_curvature;
                }

                shoot_parameters.phytomer_parameters.leaf.prototype_scale = 1.f; // leaf_scale.front().at(tip_ind);
                shoot_parameters.phytomer_parameters.leaf.pitch = 0;
                shoot_parameters.phytomer_parameters.leaf.yaw = 0;
                shoot_parameters.phytomer_parameters.leaf.roll = 0;
                if (!petiole_lengths.empty()) {
                    shoot_parameters.phytomer_parameters.leaf.leaflet_scale = leaflet_scale;
                    shoot_parameters.phytomer_parameters.leaf.leaflet_offset = leaflet_offset;
                }

                if (base_shoot) {

                    // addBaseStemShoot()/addChildShoot() re-read the shoot type from shoot_types_snapshot and
                    // ignore the locally-modified shoot_parameters above, so the saved segment count has to be
                    // written into the snapshot for the first phytomer of each shoot. Otherwise that phytomer's
                    // Tube is built with the library's length_segments while the reconstruction below uses the
                    // XML's, and the two disagree.
                    plant_instances.at(plantID).shoot_types_snapshot.at(shoot_type_label).phytomer_parameters.internode.length_segments = internode_length_segments;

                    if (!prescribed_internode_nodes.empty()) {
                        // A prescribed shoot is built from its measured node positions in one call, which
                        // reproduces the path exactly rather than re-integrating it from angles. Its phytomers
                        // are all created here, so the per-phytomer append below is skipped for this shoot.
                        const int prescribed_parent_shoot_ID = (parent_shoot_ID < 0) ? -1 : int(shoot_ID_mapping.at(parent_shoot_ID));
                        if (parent_shoot_ID >= 0 && shoot_ID_mapping.find(parent_shoot_ID) == shoot_ID_mapping.end()) {
                            helios_runtime_error("ERROR (PlantArchitecture::readPlantStructureXML): Shoot " + std::to_string(shootID) + " in '" + filename + "' names shoot " + std::to_string(parent_shoot_ID) +
                                                 " as its parent, but no such shoot appears earlier in the file. The file is incomplete or its shoots are out of order.");
                        }
                        current_shoot_ID = addShootFromNodePositions(plantID, prescribed_parent_shoot_ID, parent_node_index, prescribed_internode_nodes, prescribed_internode_radii, shoot_type_label, parent_petiole_index);
                        shoot_ID_mapping[shootID] = current_shoot_ID;
                    } else if (parent_shoot_ID < 0) { // this is the first shoot of the plant
                        current_shoot_ID = addBaseStemShoot(plantID, 1, base_rotation, internode_radius, internode_length, 1.f, 1.f, 0, shoot_type_label);
                        shoot_ID_mapping[shootID] = current_shoot_ID;
                    } else { // this is a child of an existing shoot
                        // The parent must already have been read. Shoot IDs in the file are not contiguous -
                        // writePlantStructureXML() omits pruned shoots - so this is a map lookup, and a miss means
                        // the file refers to a shoot that is not in it.
                        if (shoot_ID_mapping.find(parent_shoot_ID) == shoot_ID_mapping.end()) {
                            helios_runtime_error("ERROR (PlantArchitecture::readPlantStructureXML): Shoot " + std::to_string(shootID) + " in '" + filename + "' names shoot " + std::to_string(parent_shoot_ID) +
                                                 " as its parent, but no such shoot appears earlier in the file. The file is incomplete or its shoots are out of order.");
                        }
                        current_shoot_ID = addChildShoot(plantID, shoot_ID_mapping.at(parent_shoot_ID), parent_node_index, 1, base_rotation, internode_radius, internode_length, 1.f, 1.f, 0, shoot_type_label, parent_petiole_index);
                        shoot_ID_mapping[shootID] = current_shoot_ID;
                    }

                    // Restore the per-shoot growth state. The shoot-creating call above already built the
                    // shoot's first phytomer, and Shoot::sampleChildShootType() stamped that phytomer's
                    // vegetative buds with the type they will become -- using the build type, since the
                    // growth type is only being set now. Those buds are therefore re-stamped below;
                    // phytomers appended after this point pick up the growth type on their own.
                    auto &restored_shoot = plant_instances.at(plantID).shoot_tree.at(current_shoot_ID);
                    // Re-mark an axis continuation. The shoot was rebuilt through addChildShoot() above,
                    // which marks it a lateral branch, so without this Shoot::updateShootNodes() would
                    // displace it off its parent's axis on the first timestep after loading.
                    restored_shoot->is_axis_continuation = is_axis_continuation;
                    if (!growth_shoot_type_label.empty()) {
                        if (plant_instances.at(plantID).shoot_types_snapshot.find(growth_shoot_type_label) == plant_instances.at(plantID).shoot_types_snapshot.end()) {
                            helios_runtime_error("ERROR (PlantArchitecture::readPlantStructureXML): Shoot " + std::to_string(shootID) + " in '" + filename + "' grows as shoot type " + growth_shoot_type_label +
                                                 ", which is not defined for this plant.");
                        }
                        restored_shoot->growth_state.growth_type_label = growth_shoot_type_label;
                        restored_shoot->gravitropic_curvature = plant_instances.at(plantID).shoot_types_snapshot.at(growth_shoot_type_label).gravitropic_curvature.val();

                        for (auto &restored_phytomer: restored_shoot->phytomers) {
                            for (auto &petiole: restored_phytomer->axillary_vegetative_buds) {
                                const std::string restamped_type = restored_shoot->sampleChildShootType();
                                for (auto &vbud: petiole) {
                                    vbud.shoot_type_label = restamped_type;
                                }
                            }
                        }
                    }
                    restored_shoot->growth_state.max_nodes_growth_cap = max_nodes_growth_cap;
                    restored_shoot->growth_state.max_nodes_per_season_growth_cap = max_nodes_per_season_growth_cap;
                    restored_shoot->growth_state.internode_radius_cap = internode_radius_cap;

                    base_shoot = false;
                } else if (prescribed_internode_nodes.empty()) {
                    appendPhytomerToShoot(plantID, current_shoot_ID, shoot_parameters.phytomer_parameters, internode_radius, internode_length, 1, 1);
                }

                // A prescribed shoot was built complete above, with every phytomer at its measured position, so its phytomers are not appended one at a time and their internode vertices
                // are not overwritten from the saved lengths and angles below, which would discard exactly the measured path. The organs hanging off each of them - petioles, leaves,
                // buds - are still restored, since a phytomer built from node positions carries the shoot type's generated organs until then.
                const bool phytomer_prebuilt = !prescribed_internode_nodes.empty();
                if (phytomer_prebuilt && phytomer_index_in_file >= plant_instances.at(plantID).shoot_tree.at(current_shoot_ID)->phytomers.size()) {
                    helios_runtime_error("ERROR (PlantArchitecture::readPlantStructureXML): Shoot " + std::to_string(shootID) + " in '" + filename + "' lists more <phytomer> nodes than its <prescribed_internode_nodes> define internodes.");
                }

                // Get pointer to the phytomer this <phytomer> node describes
                auto phytomer_ptr = phytomer_prebuilt ? plant_instances.at(plantID).shoot_tree.at(current_shoot_ID)->phytomers.at(phytomer_index_in_file) : plant_instances.at(plantID).shoot_tree.at(current_shoot_ID)->phytomers.back();

                // Restore internode properties from saved values
                phytomer_ptr->internode_pitch = deg2rad(internode_pitch);
                phytomer_ptr->internode_phyllotactic_angle = deg2rad(internode_phyllotactic_angle);
                // The accumulated azimuth was computed when the phytomer was rebuilt, from an angle drawn afresh rather than the
                // saved one. Phytomers are restored in order along the shoot, so the previous one is already corrected.
                {
                    const auto &restored_phytomers = plant_instances.at(plantID).shoot_tree.at(current_shoot_ID)->phytomers;
                    const auto position = std::find(restored_phytomers.begin(), restored_phytomers.end(), phytomer_ptr);
                    const size_t index = static_cast<size_t>(position - restored_phytomers.begin());
                    phytomer_ptr->internode_phyllotactic_azimuth = (index == 0) ? 0.f : restored_phytomers.at(index - 1)->internode_phyllotactic_azimuth + phytomer_ptr->internode_phyllotactic_angle;
                }
                // The creation calls above pass internode_length as the max length, so restore the saved
                // maximum here; it sets the elongation target used by subsequent growth.
                phytomer_ptr->internode_length_max = internode_length_max;
                // An internode that was still elongating when the file was written has to come back still
                // elongating. Every shoot above is rebuilt at elongation fraction 1, so without this the
                // restored internode believes it has already reached internode_length_max and never grows
                // again -- a plant saved mid-season and reloaded kept expanding its leaves on a frozen stem.
                // Files written before <internode_length_max> existed default it to the current length, which
                // gives a fraction of 1 and leaves those plants as they were.
                if (internode_length_max > 0.f) {
                    phytomer_ptr->current_internode_scale_factor = fmin(1.f, internode_length / internode_length_max);
                }
                phytomer_ptr->age = phytomer_age;
                if (leaf_flexibility >= 0.f) {
                    phytomer_ptr->leaf_flexibility = leaf_flexibility;
                }

                // The perturbations were parsed above and used to rebuild this phytomer's internode
                // vertices, but were never stored on the phytomer itself. writePlantStructureXML()
                // reads them back off the phytomer, so without this a saved plant lost its branch
                // tortuosity and re-exported as a set of straight internodes.
                phytomer_ptr->internode_curvature_perturbations = curvature_perturbations;
                phytomer_ptr->internode_yaw_perturbations = yaw_perturbations;

                // Get shoot pointer for internode geometry restoration
                auto shoot_ptr = plant_instances.at(plantID).shoot_tree.at(current_shoot_ID);
                uint phytomer_index_in_shoot = phytomer_prebuilt ? phytomer_index_in_file : uint(shoot_ptr->phytomers.size() - 1);

                // Helper function to recompute internode orientation vectors from parent phytomer context
                auto recomputeInternodeOrientationVectors_local = [this, plantID](std::shared_ptr<Phytomer> phytomer_ptr, uint phytomer_index_in_shoot, float internode_pitch_rad, float internode_phyllotactic_angle_rad,
                                                                                  helios::vec3 &out_internode_axis_initial, helios::vec3 &out_petiole_rotation_axis, helios::vec3 &out_shoot_bending_axis) {
                    using helios::make_vec3;
                    using helios::rotatePointAboutLine;
                    using helios::nullorigin;
                    using helios::cross;

                    // Get parent axes
                    helios::vec3 parent_internode_axis = make_vec3(0, 0, 1);
                    helios::vec3 parent_petiole_axis = make_vec3(0, -1, 0);

                    // A petiole-free parent has no petiole axis to read, so the ghost petiole is substituted --
                    // the same substitution Shoot::appendPhytomerInternal() makes when it builds the phytomer in
                    // the first place. Reading the axis directly here meant readPlantStructureXML() threw for any
                    // plant whose shoot type sets petioles_per_internode = 0, which is the normal shape for a
                    // leafless woody skeleton, so such a plant could be written but never read back.
                    if (phytomer_index_in_shoot > 0) {
                        auto prev_phytomer = phytomer_ptr->parent_shoot_ptr->phytomers.at(phytomer_index_in_shoot - 1);
                        parent_internode_axis = prev_phytomer->getInternodeAxisVector(1.0f);
                        parent_petiole_axis = prev_phytomer->getPetioleAxisVectorOrGhost(0, parent_internode_axis, phytomer_index_in_shoot - 1);
                    } else if (phytomer_ptr->parent_shoot_ptr->parent_shoot_ID >= 0) {
                        int parent_shoot_id = phytomer_ptr->parent_shoot_ptr->parent_shoot_ID;
                        uint parent_node_index = phytomer_ptr->parent_shoot_ptr->parent_node_index;
                        uint parent_petiole_index = phytomer_ptr->parent_shoot_ptr->parent_petiole_index;
                        auto &parent_shoot = plant_instances.at(plantID).shoot_tree.at(parent_shoot_id);
                        auto parent_phytomer = parent_shoot->phytomers.at(parent_node_index);
                        parent_internode_axis = parent_phytomer->getInternodeAxisVector(1.0f);
                        parent_petiole_axis = parent_phytomer->getPetioleAxisVectorOrGhost(parent_petiole_index, parent_internode_axis, parent_node_index);
                    }

                    helios::vec3 petiole_rotation_axis = cross(parent_internode_axis, parent_petiole_axis);
                    if (petiole_rotation_axis.magnitude() < 1e-6f) {
                        petiole_rotation_axis = make_vec3(1, 0, 0);
                    } else {
                        petiole_rotation_axis.normalize();
                    }

                    helios::vec3 internode_axis = parent_internode_axis;

                    if (phytomer_index_in_shoot == 0) {
                        AxisRotation shoot_base_rotation = phytomer_ptr->parent_shoot_ptr->base_rotation;
                        if (internode_pitch_rad != 0.f) {
                            internode_axis = rotatePointAboutLine(internode_axis, nullorigin, petiole_rotation_axis, 0.5f * internode_pitch_rad);
                        }
                        if (shoot_base_rotation.roll != 0.f) {
                            petiole_rotation_axis = rotatePointAboutLine(petiole_rotation_axis, nullorigin, parent_internode_axis, shoot_base_rotation.roll);
                            internode_axis = rotatePointAboutLine(internode_axis, nullorigin, parent_internode_axis, shoot_base_rotation.roll);
                        }
                        if (shoot_base_rotation.pitch != 0.f) {
                            helios::vec3 base_pitch_axis = -1.0f * cross(parent_internode_axis, parent_petiole_axis);
                            petiole_rotation_axis = rotatePointAboutLine(petiole_rotation_axis, nullorigin, base_pitch_axis, -shoot_base_rotation.pitch);
                            internode_axis = rotatePointAboutLine(internode_axis, nullorigin, base_pitch_axis, -shoot_base_rotation.pitch);
                        }
                        if (shoot_base_rotation.yaw != 0.f) {
                            petiole_rotation_axis = rotatePointAboutLine(petiole_rotation_axis, nullorigin, parent_internode_axis, shoot_base_rotation.yaw);
                            internode_axis = rotatePointAboutLine(internode_axis, nullorigin, parent_internode_axis, shoot_base_rotation.yaw);
                        }
                    } else {
                        if (internode_pitch_rad != 0.f) {
                            internode_axis = rotatePointAboutLine(internode_axis, nullorigin, petiole_rotation_axis, -1.25f * internode_pitch_rad);
                        }
                    }

                    helios::vec3 shoot_bending_axis = cross(internode_axis, make_vec3(0, 0, 1));
                    if (internode_axis == make_vec3(0, 0, 1)) {
                        shoot_bending_axis = make_vec3(0, 1, 0);
                    } else {
                        shoot_bending_axis.normalize();
                    }

                    out_internode_axis_initial = internode_axis;
                    out_petiole_rotation_axis = petiole_rotation_axis;
                    out_shoot_bending_axis = shoot_bending_axis;
                };

                // internode_length_segments defaults to 1 when the tag is absent, so a zero here means a
                // malformed file. Reject it rather than dividing by zero below.
                if (internode_length_segments == 0) {
                    helios_runtime_error("ERROR (PlantArchitecture::readPlantStructureXML): <internode_length_segments> is zero for a phytomer on shoot " + std::to_string(shootID) +
                                         ". An internode must have at least one length segment.");
                }

                // Reconstruct internode geometry from parameters
                // Step 1: Compute base position
                helios::vec3 internode_base;
                if (phytomer_index_in_shoot == 0) {
                    // First phytomer in this shoot
                    if (shoot_ptr->parent_shoot_ID < 0) {
                        // Base shoot: use plant base position from plant instance
                        internode_base = plant_instances.at(plantID).base_position;
                    } else {
                        // Child shoot: get base from SAVED parent internode tip (petioles not reconstructed yet)
                        // Note: Cannot use parent petiole tip because petioles are reconstructed later in the loop
                        int parent_shoot_id = shoot_ptr->parent_shoot_ID;
                        uint parent_node_index = shoot_ptr->parent_node_index;
                        auto &parent_shoot = plant_instances.at(plantID).shoot_tree.at(parent_shoot_id);

                        // Use the saved internode tip from the parent phytomer
                        internode_base = parent_shoot->shoot_internode_vertices.at(parent_node_index).back();
                    }
                } else {
                    // Subsequent phytomers: use previous phytomer's tip
                    internode_base = shoot_ptr->shoot_internode_vertices[phytomer_index_in_shoot - 1].back();
                }

                // Step 2: Recompute orientation vectors from parent context
                helios::vec3 internode_axis_initial;
                helios::vec3 petiole_rotation_axis;
                helios::vec3 shoot_bending_axis;

                recomputeInternodeOrientationVectors_local(phytomer_ptr, phytomer_index_in_shoot, deg2rad(internode_pitch), deg2rad(internode_phyllotactic_angle), internode_axis_initial, petiole_rotation_axis, shoot_bending_axis);

                // Step 3: Reconstruct geometry segment-by-segment
                std::vector<helios::vec3> reconstructed_vertices(internode_length_segments + 1);
                std::vector<float> reconstructed_radii(internode_length_segments + 1);

                reconstructed_vertices[0] = internode_base;
                reconstructed_radii[0] = internode_radius;

                float dr = internode_length / float(internode_length_segments);

                // Arc length each segment is curved over, which is zero for an internode that was built without curvature. This
                // must be the step the internode was built with: Phytomer::scaleInternodeMaxLength() changes internode_length_max
                // after the internode has been built, so the two are not interchangeable.
                float curvature_step = internode_curvature_step;
                if (internode_curvature_step < 0.f) {
                    // A file written before the step was saved. The internode was curved if its shoot bends under gravity or it
                    // recorded any tortuosity, and the saved maximum length is the only record of the step it was built with. A
                    // prescribed internode is never curved.
                    const bool has_tortuosity = std::any_of(curvature_perturbations.begin(), curvature_perturbations.end(), [](float perturbation) { return perturbation != 0.f; }) ||
                                                std::any_of(yaw_perturbations.begin(), yaw_perturbations.end(), [](float perturbation) { return perturbation != 0.f; });
                    curvature_step = (!phytomer_prebuilt && phytomer_index_in_shoot > 0 && (shoot_ptr->gravitropic_curvature != 0.f || has_tortuosity)) ? internode_length_max / float(internode_length_segments) : 0.f;
                }
                if (curvature_step > 0.f && curvature_perturbations.size() < internode_length_segments) {
                    helios_runtime_error("ERROR (PlantArchitecture::readPlantStructureXML): A phytomer on shoot " + std::to_string(shootID) + " in '" + filename + "' has " + std::to_string(internode_length_segments) +
                                         " internode segments but " + std::to_string(curvature_perturbations.size()) + " values in <curvature_perturbations>. A curved internode needs one value for each segment.");
                }
                if (curvature_step > 0.f && azimuthal_restoring_angles_saved && azimuthal_restoring_angles.size() < internode_length_segments) {
                    helios_runtime_error("ERROR (PlantArchitecture::readPlantStructureXML): A phytomer on shoot " + std::to_string(shootID) + " in '" + filename + "' has " + std::to_string(internode_length_segments) +
                                         " internode segments but " + std::to_string(azimuthal_restoring_angles.size()) + " values in <azimuthal_restoring_angles>. A curved internode needs one value for each segment.");
                }
                if (curvature_step > 0.f && gravitropic_angles_saved && gravitropic_angles.size() < internode_length_segments) {
                    helios_runtime_error("ERROR (PlantArchitecture::readPlantStructureXML): A phytomer on shoot " + std::to_string(shootID) + " in '" + filename + "' has " + std::to_string(internode_length_segments) +
                                         " internode segments but " + std::to_string(gravitropic_angles.size()) + " values in <gravitropic_angles>. A curved internode needs one value for each segment.");
                }
                phytomer_ptr->internode_curvature_arc_length_step = curvature_step;
                // The angles applied to each segment are collected in the reconstruction loop below
                phytomer_ptr->internode_azimuthal_restoring_angles.assign(internode_length_segments, 0.f);
                phytomer_ptr->internode_gravitropic_angles.assign(internode_length_segments, 0.f);

                // Re-derive the horizontal heading the shoot set out on, which the azimuthal restoring force below pulls back
                // toward. As in the Phytomer constructor, it is the heading of the first phytomer of the shoot whose axis is not
                // vertical before any curvature is applied. The shoot was rebuilt above with freshly drawn angles, so the heading
                // recorded then is not the grown one.
                if (!phytomer_prebuilt && !shoot_initial_heading_restored) {
                    helios::vec3 heading = make_vec3(internode_axis_initial.x, internode_axis_initial.y, 0.f);
                    if (heading.magnitude() > 1e-4f) {
                        shoot_ptr->initial_heading_horizontal = heading.normalize();
                        shoot_initial_heading_restored = true;
                    } else {
                        shoot_ptr->initial_heading_horizontal = make_vec3(0, 0, 0);
                    }
                }

                helios::vec3 internode_axis = internode_axis_initial;

                for (int i = 1; i <= internode_length_segments; i++) {
                    // Apply gravitropic curvature + SAVED perturbations
                    if (curvature_step > 0.f) {
                        // The saved angle is replayed. A file written before it was saved has it recomputed, which must stay in
                        // lockstep with the equivalent block in the Phytomer constructor in PlantArchitecture.cpp, including the
                        // asymmetry of the inclination factor about horizontal. That is exact unless the axis lies nearly
                        // horizontal, where rounding decides which side of the jump in the factor it falls on.
                        float gravitropic_angle;
                        if (gravitropic_angles_saved) {
                            gravitropic_angle = gravitropic_angles[i - 1];
                        } else {
                            float current_curvature_fact = 0.5f - internode_axis.z / 2.0f;
                            if (internode_axis.z < 0) {
                                current_curvature_fact *= 2.0f;
                            }
                            gravitropic_angle = shoot_ptr->gravitropic_curvature * current_curvature_fact * curvature_step;
                        }
                        phytomer_ptr->internode_gravitropic_angles[i - 1] = gravitropic_angle;

                        // Azimuthal restoring force. The saved angle is replayed. A file written before it was saved has it
                        // recomputed from the heading before this segment is bent, as the Phytomer constructor does; that is
                        // exact unless the heading lies nearly opposite the initial one, where rounding decides which way it turns.
                        float azimuthal_restoring_angle = 0.f;
                        if (azimuthal_restoring_angles_saved) {
                            azimuthal_restoring_angle = azimuthal_restoring_angles[i - 1];
                        } else if (shoot_ptr->initial_heading_horizontal.magnitude() > 1e-6f) {
                            helios::vec3 current_heading = make_vec3(internode_axis.x, internode_axis.y, 0.f);
                            if (current_heading.magnitude() > 1e-4f) {
                                current_heading.normalize();
                                float persistence_length = shoot_ptr->shoot_parameters.tortuosity_persistence_length.val();
                                if (persistence_length <= 0.f) {
                                    persistence_length = 0.5f;
                                }
                                const helios::vec3 &target = shoot_ptr->initial_heading_horizontal;
                                float deviation = std::acos(std::clamp(current_heading * target, -1.f, 1.f)) * 180.f / float(M_PI);
                                float sense = (current_heading.x * target.y - current_heading.y * target.x) >= 0.f ? 1.f : -1.f;
                                azimuthal_restoring_angle = sense * deviation * std::min(1.f, curvature_step / persistence_length);
                            }
                        }
                        phytomer_ptr->internode_azimuthal_restoring_angles[i - 1] = azimuthal_restoring_angle;

                        // The bending axis shrinks to zero length as the shoot approaches vertical, so it must be normalized
                        // before it is used to construct the orthogonal transverse axis.
                        helios::vec3 bending_axis_normalized = shoot_bending_axis;
                        if (bending_axis_normalized.magnitude() > 1e-4f) {
                            bending_axis_normalized.normalize();

                            float bending_angle = deg2rad(gravitropic_angle + curvature_perturbations[i - 1]);
                            internode_axis = rotatePointAboutLine(internode_axis, nullorigin, bending_axis_normalized, bending_angle);

                            // Apply the orthogonal saved noise component about the transverse axis of the shoot frame
                            if (!yaw_perturbations.empty() && (i - 1) < yaw_perturbations.size()) {
                                helios::vec3 transverse_axis = cross(internode_axis, bending_axis_normalized);
                                if (transverse_axis.magnitude() > 1e-4f) {
                                    transverse_axis.normalize();
                                    float transverse_angle = deg2rad(yaw_perturbations[i - 1]);
                                    internode_axis = rotatePointAboutLine(internode_axis, nullorigin, transverse_axis, transverse_angle);
                                }
                            }

                            // Apply the azimuthal correction about the vertical axis
                            if (std::fabs(azimuthal_restoring_angle) > 1e-6f) {
                                internode_axis = rotatePointAboutLine(internode_axis, nullorigin, make_vec3(0, 0, 1), deg2rad(azimuthal_restoring_angle));
                            }

                            internode_axis.normalize();
                        }
                    }

                    // NOTE: Skip collision avoidance and attraction (environment-dependent, lines 1655-1693)

                    // Position next vertex
                    reconstructed_vertices[i] = reconstructed_vertices[i - 1] + dr * internode_axis;
                    reconstructed_radii[i] = internode_radius;
                }

                // Store the reconstructed geometry using the shoot's vertex-sharing convention: the first
                // phytomer on a shoot stores all Ndiv+1 nodes, while every later phytomer omits its node 0
                // because that node is the previous phytomer's last node. This must mirror the
                // "if (shoot_index.x == 0)" branch in the Phytomer constructor exactly -- the internode Tube
                // was built by the growth API with (Ndiv+1) + (P-1)*Ndiv nodes, and Shoot::updateShootNodes()
                // pushes flatten(shoot_internode_vertices) straight into it, so storing Ndiv+1 nodes for every
                // phytomer makes the flattened array P-1 nodes too long and the next setTubeRadii() throws.
                // Consumers that walk these vectors (Phytomer::getInternodeNodePositions(),
                // Phytomer::setInternodeLengthScaleFraction()) likewise assume the shared node is absent.
                if (phytomer_prebuilt) {
                    // The measured internode path of a prescribed shoot is kept exactly as it was rebuilt from its node positions.
                } else if (phytomer_index_in_shoot == 0) {
                    shoot_ptr->shoot_internode_vertices[phytomer_index_in_shoot] = reconstructed_vertices;
                    shoot_ptr->shoot_internode_radii[phytomer_index_in_shoot] = reconstructed_radii;
                } else {
                    shoot_ptr->shoot_internode_vertices[phytomer_index_in_shoot].assign(reconstructed_vertices.begin() + 1, reconstructed_vertices.end());
                    shoot_ptr->shoot_internode_radii[phytomer_index_in_shoot].assign(reconstructed_radii.begin() + 1, reconstructed_radii.end());
                }
                // The node is now where the file says it is, not where the constructor put it, and the organs placed on it below are placed there. Phytomer::setPetioleBase() moves a phytomer's
                // organs by how far the node has moved since they were seated, so it has to be told they are seated here; a phytomer with petioles carries this in its first petiole's base, which is
                // set below, but one without petioles has only this.
                shoot_ptr->phytomers.at(phytomer_index_in_shoot)->seated_node_position = shoot_ptr->shoot_internode_vertices[phytomer_index_in_shoot].back();

                // Helper function to recompute petiole orientation vectors from parent phytomer context
                auto recomputePetioleOrientationVectors = [this, plantID](std::shared_ptr<Phytomer> phytomer_ptr, uint petiole_index, uint phytomer_index_in_shoot, float petiole_pitch_rad, float internode_phyllotactic_angle_rad,
                                                                          helios::vec3 &out_petiole_axis_initial, helios::vec3 &out_petiole_rotation_axis) {
                    using helios::make_vec3;
                    using helios::rotatePointAboutLine;
                    using helios::nullorigin;
                    using helios::cross;

                    // Step 1: Get parent axes for rotation axis computation
                    helios::vec3 parent_internode_axis = make_vec3(0, 0, 1); // default for base shoot
                    helios::vec3 parent_petiole_axis = make_vec3(0, -1, 0); // default for base shoot

                    // Get actual parent axes if available
                    if (phytomer_index_in_shoot > 0) {
                        // Previous phytomer in same shoot
                        auto prev_phytomer = phytomer_ptr->parent_shoot_ptr->phytomers.at(phytomer_index_in_shoot - 1);
                        parent_internode_axis = prev_phytomer->getInternodeAxisVector(1.0f);
                        parent_petiole_axis = prev_phytomer->getPetioleAxisVector(0.f, 0);
                    } else if (phytomer_ptr->parent_shoot_ptr->parent_shoot_ID >= 0) {
                        // First phytomer of child shoot - get from parent phytomer via shoot_tree
                        int parent_shoot_id = phytomer_ptr->parent_shoot_ptr->parent_shoot_ID;
                        uint parent_node_index = phytomer_ptr->parent_shoot_ptr->parent_node_index;
                        uint parent_petiole_index = phytomer_ptr->parent_shoot_ptr->parent_petiole_index;

                        auto &parent_shoot = plant_instances.at(plantID).shoot_tree.at(parent_shoot_id);
                        auto parent_phytomer = parent_shoot->phytomers.at(parent_node_index);
                        parent_internode_axis = parent_phytomer->getInternodeAxisVector(1.0f);
                        parent_petiole_axis = parent_phytomer->getPetioleAxisVector(0.f, parent_petiole_index);
                    }

                    // Step 2: Compute base petiole_rotation_axis from parent axes (matches line 1530)
                    helios::vec3 petiole_rotation_axis = cross(parent_internode_axis, parent_petiole_axis);
                    if (petiole_rotation_axis.magnitude() < 1e-6f) {
                        petiole_rotation_axis = make_vec3(1, 0, 0);
                    } else {
                        petiole_rotation_axis.normalize();
                    }

                    // Step 3: Compute internode axis with CORRECT order (matches lines 1528-1578)
                    helios::vec3 internode_axis = parent_internode_axis;
                    float internode_pitch_rad = phytomer_ptr->internode_pitch;


                    if (phytomer_index_in_shoot == 0) {
                        // First phytomer: apply rotations in CORRECT order

                        // 1. Internode pitch FIRST (line 1539) using UNMODIFIED petiole_rotation_axis
                        if (internode_pitch_rad != 0.f) {
                            internode_axis = rotatePointAboutLine(internode_axis, nullorigin, petiole_rotation_axis, 0.5f * internode_pitch_rad);
                        }

                        // 2. THEN apply shoot base rotations to BOTH axes (lines 1548-1564)
                        AxisRotation shoot_base_rotation = phytomer_ptr->parent_shoot_ptr->base_rotation;

                        if (shoot_base_rotation.roll != 0.f) {
                            petiole_rotation_axis = rotatePointAboutLine(petiole_rotation_axis, nullorigin, parent_internode_axis, shoot_base_rotation.roll);
                            internode_axis = rotatePointAboutLine(internode_axis, nullorigin, parent_internode_axis, shoot_base_rotation.roll);
                        }

                        if (shoot_base_rotation.pitch != 0.f) {
                            helios::vec3 base_pitch_axis = -1.0f * cross(parent_internode_axis, parent_petiole_axis);
                            petiole_rotation_axis = rotatePointAboutLine(petiole_rotation_axis, nullorigin, base_pitch_axis, -shoot_base_rotation.pitch);
                            internode_axis = rotatePointAboutLine(internode_axis, nullorigin, base_pitch_axis, -shoot_base_rotation.pitch);
                        }

                        if (shoot_base_rotation.yaw != 0.f) {
                            petiole_rotation_axis = rotatePointAboutLine(petiole_rotation_axis, nullorigin, parent_internode_axis, shoot_base_rotation.yaw);
                            internode_axis = rotatePointAboutLine(internode_axis, nullorigin, parent_internode_axis, shoot_base_rotation.yaw);
                        }
                    } else {
                        // Non-first phytomer: apply internode pitch (scaled by -1.25, line 1576)
                        if (internode_pitch_rad != 0.f) {
                            internode_axis = rotatePointAboutLine(internode_axis, nullorigin, petiole_rotation_axis, -1.25f * internode_pitch_rad);
                        }
                    }


                    // Step 5: Start with internode axis (matches line 1739)
                    helios::vec3 petiole_axis = internode_axis;

                    // Step 6: Apply petiole pitch rotation (matches line 1753)
                    petiole_axis = rotatePointAboutLine(petiole_axis, nullorigin, petiole_rotation_axis, std::abs(petiole_pitch_rad));

                    // Step 7: Apply phyllotactic rotation (for non-first phytomers, matches line 1758-1760)
                    if (phytomer_index_in_shoot != 0 && std::abs(internode_phyllotactic_angle_rad) > 0) {
                        petiole_axis = rotatePointAboutLine(petiole_axis, nullorigin, internode_axis, internode_phyllotactic_angle_rad);
                        petiole_rotation_axis = rotatePointAboutLine(petiole_rotation_axis, nullorigin, internode_axis, internode_phyllotactic_angle_rad);
                    }

                    // Step 8: Apply bud rotation (for multi-petiole phytomers, matches line 1770-1773)
                    if (petiole_index > 0) {
                        uint petioles_per_internode = phytomer_ptr->phytomer_parameters.petiole.petioles_per_internode;
                        float budrot = float(petiole_index) * 2.0f * float(M_PI) / float(petioles_per_internode);
                        petiole_axis = rotatePointAboutLine(petiole_axis, nullorigin, internode_axis, budrot);
                        petiole_rotation_axis = rotatePointAboutLine(petiole_rotation_axis, nullorigin, internode_axis, budrot);
                    }

                    // Return computed vectors
                    out_petiole_axis_initial = petiole_axis;
                    out_petiole_rotation_axis = petiole_rotation_axis;
                };

                // Lambda to recompute peduncle orientation vectors from parent context
                auto recomputePeduncleOrientationVectors = [this, plantID](std::shared_ptr<Phytomer> phytomer_ptr, uint petiole_index, uint phytomer_index_in_shoot, float peduncle_pitch_rad, float peduncle_roll_rad, float peduncle_yaw_rad, const AxisRotation &base_rotation,
                                                                           vec3 &out_peduncle_axis_initial, vec3 &out_peduncle_rotation_axis) -> void {
                    // Step 1: Get parent internode axis at tip (fraction=1.0)
                    vec3 peduncle_axis = phytomer_ptr->getAxisVector(1.f, phytomer_ptr->getInternodeNodePositions());

                    // Step 2: Compute inflorescence_bending_axis from parent context
                    // This logic mirrors PlantArchitecture.cpp lines 976-1009 for parent_internode_axis
                    // and line 2041 for inflorescence_bending_axis
                    vec3 parent_internode_axis = make_vec3(0, 0, 1); // default for base shoot

                    // Get actual parent internode axis if available
                    if (phytomer_index_in_shoot > 0) {
                        // Previous phytomer in same shoot
                        auto prev_phytomer = phytomer_ptr->parent_shoot_ptr->phytomers.at(phytomer_index_in_shoot - 1);
                        parent_internode_axis = prev_phytomer->getInternodeAxisVector(1.0f);
                    } else if (phytomer_ptr->parent_shoot_ptr->parent_shoot_ID >= 0) {
                        // First phytomer of child shoot - get from parent phytomer via shoot_tree
                        int parent_shoot_id = phytomer_ptr->parent_shoot_ptr->parent_shoot_ID;
                        uint parent_node_index = phytomer_ptr->parent_shoot_ptr->parent_node_index;

                        auto &parent_shoot = plant_instances.at(plantID).shoot_tree.at(parent_shoot_id);
                        auto parent_phytomer = parent_shoot->phytomers.at(parent_node_index);
                        parent_internode_axis = parent_phytomer->getInternodeAxisVector(1.0f);
                    }

                    // Get current phytomer's petiole axis (NOT parent phytomer's petiole axis)
                    vec3 current_petiole_axis;
                    if (phytomer_ptr->petiole_vertices.empty()) {
                        // No petiole: the petiole the phytomer would have had stands in, as it does where the Phytomer constructor sets the axis its peduncles are pitched about. Using the parent
                        // internode here instead made the cross product below vanish, so every such peduncle was read back pitched about the x axis whichever way it had been built.
                        current_petiole_axis = phytomer_ptr->getPetioleAxisVectorOrGhost(petiole_index, phytomer_ptr->getAxisVector(1.f, phytomer_ptr->getInternodeNodePositions()), phytomer_index_in_shoot);
                    } else {
                        // Use actual curved petiole geometry at base (fraction=0.f) to match generation behavior
                        current_petiole_axis = phytomer_ptr->getPetioleAxisVector(0.f, petiole_index);
                    }

                    vec3 inflorescence_bending_axis_actual = cross(parent_internode_axis, current_petiole_axis);
                    if (inflorescence_bending_axis_actual.magnitude() < 0.001f) {
                        inflorescence_bending_axis_actual = make_vec3(1, 0, 0);
                    }
                    inflorescence_bending_axis_actual.normalize();

                    // Step 3: Apply peduncle pitch rotation
                    if (peduncle_pitch_rad != 0.f || base_rotation.pitch != 0.f) {
                        peduncle_axis = rotatePointAboutLine(peduncle_axis, nullorigin, inflorescence_bending_axis_actual, peduncle_pitch_rad + base_rotation.pitch);
                    }

                    // Step 4: Apply azimuthal alignment to parent petiole
                    vec3 internode_axis = phytomer_ptr->getAxisVector(1.f, phytomer_ptr->getInternodeNodePositions());
                    vec3 parent_petiole_base_axis = phytomer_ptr->petiole_vertices.empty() ? internode_axis : phytomer_ptr->getPetioleAxisVector(0.f, petiole_index);

                    float parent_petiole_azimuth = -std::atan2(parent_petiole_base_axis.y, parent_petiole_base_axis.x);
                    float current_peduncle_azimuth = -std::atan2(peduncle_axis.y, peduncle_axis.x);
                    float azimuthal_rotation = current_peduncle_azimuth - parent_petiole_azimuth;

                    peduncle_axis = rotatePointAboutLine(peduncle_axis, nullorigin, internode_axis, azimuthal_rotation);
                    inflorescence_bending_axis_actual = rotatePointAboutLine(inflorescence_bending_axis_actual, nullorigin, internode_axis, azimuthal_rotation);

                    // Step 4b: Turn the peduncle about the internode away from the leaf, as Phytomer::updateInflorescence() does
                    if (peduncle_yaw_rad != 0.f) {
                        peduncle_axis = rotatePointAboutLine(peduncle_axis, nullorigin, internode_axis, peduncle_yaw_rad);
                        inflorescence_bending_axis_actual = rotatePointAboutLine(inflorescence_bending_axis_actual, nullorigin, internode_axis, peduncle_yaw_rad);
                    }

                    // Step 5: Return computed vectors
                    out_peduncle_axis_initial = peduncle_axis;
                    out_peduncle_rotation_axis = inflorescence_bending_axis_actual;
                };

                // Whether the leaves sit on the stem is taken from the file rather than from how the phytomer was just rebuilt, which for the first phytomer of a shoot follows the current shoot type.
                if (!petiole_lengths.empty()) {
                    phytomer_ptr->leaf_is_sessile = leaf_is_sessile;
                }

                // Restore petiole properties and reconstruct geometry from bulk parameters
                for (size_t p = 0; p < petiole_lengths.size(); p++) {
                    if (p < phytomer_ptr->petiole_length.size()) {

                        // Store bulk parameters in phytomer
                        phytomer_ptr->petiole_length.at(p) = petiole_lengths[p];
                        phytomer_ptr->petiole_pitch.at(p) = deg2rad(petiole_pitches[p]);
                        phytomer_ptr->petiole_curvature.at(p) = petiole_curvatures[p];
                        phytomer_ptr->petiole_taper.at(p) = petiole_tapers[p];
                        phytomer_ptr->current_leaf_scale_factor.at(p) = current_leaf_scale_factors[p];
                        phytomer_ptr->current_petiole_scale_factor.at(p) = current_petiole_scale_factors[p];
                        // The length the petiole is still growing toward, recovered from the length it has reached and the
                        // fraction of the way there it is. A petiole whose elongation was pinned - a prescribed centerline,
                        // say - was saved at a fraction of 1 and so is restored already fully elongated.
                        if (current_petiole_scale_factors[p] > 0.f) {
                            phytomer_ptr->petiole_length_max.at(p) = petiole_lengths[p] / current_petiole_scale_factors[p];
                        } else {
                            phytomer_ptr->petiole_length_max.at(p) = petiole_lengths[p];
                        }

                        // Update phytomer parameters for geometry construction
                        phytomer_ptr->phytomer_parameters.petiole.length_segments = petiole_length_segments_all[p];
                        phytomer_ptr->phytomer_parameters.petiole.radial_subdivisions = petiole_radial_subdivisions_all[p];

                        // Reconstruct petiole vertices and radii using exact construction algorithm
                        uint Ndiv_petiole_length = std::max(uint(1), petiole_length_segments_all[p]);
                        uint Ndiv_petiole_radius = std::max(uint(3), petiole_radial_subdivisions_all[p]);

                        phytomer_ptr->petiole_vertices.at(p).resize(Ndiv_petiole_length + 1);
                        phytomer_ptr->petiole_radii.at(p).resize(Ndiv_petiole_length + 1);

                        // Set base vertex and radius
                        // Auto-calculate petiole base from current phytomer's internode tip
                        phytomer_ptr->petiole_vertices.at(p).at(0) = shoot_ptr->shoot_internode_vertices[phytomer_index_in_shoot].back();
                        phytomer_ptr->petiole_radii.at(p).at(0) = petiole_radii_values[p];

                        // Compute segment length. Two are needed, as in the Phytomer constructor: the
                        // curvature is integrated over the segment length of the MATURE petiole while the
                        // vertices are stepped along the segment length of the petiole at its current size.
                        // Using the current length for both, as this did, under-rotated the axis of every
                        // petiole that had not finished expanding, so a reloaded plant's petioles pointed a
                        // degree or two away from where the grown plant had them and every leaf hanging off
                        // them inherited the error. The mature length is recovered the same way the mature leaf
                        // size is, from the length the petiole has reached and how far along its elongation it is.
                        float dr_petiole = petiole_lengths[p] / float(Ndiv_petiole_length);
                        float dr_petiole_max = phytomer_ptr->petiole_length_max.at(p) / float(Ndiv_petiole_length);

                        // Recompute orientation vectors from parent context
                        vec3 recomputed_axis;
                        vec3 recomputed_rotation_axis;

                        if (p < have_saved_petiole_axes_all.size() && have_saved_petiole_axes_all[p]) {
                            // Use the axes the petiole was actually built from. Re-deriving them replays a
                            // rotation chain anchored on the PREVIOUS phytomer's petiole, so any discrepancy
                            // propagates up the shoot and is worst at the growing tip, where the youngest
                            // phytomers sit furthest along the chain.
                            recomputed_axis = saved_petiole_axis_initial_all[p];
                            recomputed_rotation_axis = saved_petiole_rotation_axis_all[p];
                        } else {
                            // A file written before the axes were recorded. Re-derivation is what such a file
                            // has always been read with, so its accuracy is unchanged rather than regressed.
                            recomputePetioleOrientationVectors(phytomer_ptr,
                                                               p, // petiole index
                                                               phytomer_index_in_shoot,
                                                               phytomer_ptr->petiole_pitch.at(p), // already in radians
                                                               phytomer_ptr->internode_phyllotactic_angle, // already in radians
                                                               recomputed_axis, recomputed_rotation_axis);
                        }

                        vec3 petiole_axis_actual = recomputed_axis;
                        vec3 petiole_rotation_axis_actual = recomputed_rotation_axis;

                        // Restore the axes on the phytomer so that a plant read and written again carries the
                        // same values, rather than the round-trip degrading each time it is repeated.
                        phytomer_ptr->petiole_axis_initial.at(p) = recomputed_axis;
                        phytomer_ptr->petiole_rotation_axis.at(p) = recomputed_rotation_axis;

                        // Create segments with curvature (matches construction algorithm at line 1830-1837)
                        for (int j = 1; j <= Ndiv_petiole_length; j++) {
                            // Apply curvature rotation
                            if (fabs(petiole_curvatures[p]) > 0) {
                                petiole_axis_actual = rotatePointAboutLine(petiole_axis_actual, nullorigin, petiole_rotation_axis_actual, -deg2rad(petiole_curvatures[p] * dr_petiole_max));
                            }

                            // Position next vertex
                            phytomer_ptr->petiole_vertices.at(p).at(j) = phytomer_ptr->petiole_vertices.at(p).at(j - 1) + dr_petiole * petiole_axis_actual;

                            // Apply taper to radius. The saved base radius is already the petiole's current radius, so it is not scaled by the leaf growth fraction again: doing so thinned every node beyond the
                            // base of a still-expanding petiole by its growth fraction, and since bending stiffness goes with the fourth power of radius it also made such a petiole far too compliant.
                            phytomer_ptr->petiole_radii.at(p).at(j) = petiole_radii_values[p] * (1.0f - petiole_tapers[p] / float(Ndiv_petiole_length) * float(j));
                        }
                        // The centerline was rebuilt at its rest shape, which is what it is bent from once its leaves are in place below.
                        phytomer_ptr->recordPetioleRestShape(uint(p));

                        // Rebuild petiole Context geometry
                        if (context_ptr->doesObjectExist(phytomer_ptr->petiole_objIDs[p])) {
                            context_ptr->deleteObject(phytomer_ptr->petiole_objIDs[p]);
                        }
                        std::vector<RGBcolor> petiole_colors(phytomer_ptr->petiole_radii[p].size(), phytomer_ptr->phytomer_parameters.petiole.color);
                        phytomer_ptr->petiole_objIDs[p] = makePetioleTube(Ndiv_petiole_radius, phytomer_ptr->petiole_vertices[p], phytomer_ptr->petiole_radii[p], petiole_colors, context_ptr);

                        // Set primitive data labels
                        if (context_ptr->doesObjectExist(phytomer_ptr->petiole_objIDs[p])) {
                            context_ptr->setPrimitiveData(context_ptr->getObjectPrimitiveUUIDs(phytomer_ptr->petiole_objIDs[p]), "object_label", "petiole");
                            std::string petiole_material_name = plant_instances.at(plantID).plant_name + "_" + shoot_type_label + "_petiole";
                            nameOrganMaterials(phytomer_ptr->petiole_objIDs[p], petiole_material_name);
                        }

                        // A measured centerline is re-imposed over the reconstruction above, exactly as setPetioleNodePositions() imposed it on the saved plant.
                        if (p < prescribed_petiole_nodes_all.size() && !prescribed_petiole_nodes_all[p].empty()) {
                            phytomer_ptr->setPetioleNodePositions(uint(p), prescribed_petiole_nodes_all[p], prescribed_petiole_radii_all[p]);
                        }

                        // Restore saved leaf base positions (already in saved_leaf_bases_all_petioles)
                        if (p < saved_leaf_bases_all_petioles.size() && !saved_leaf_bases_all_petioles[p].empty()) {
                            for (size_t leaf = 0; leaf < phytomer_ptr->leaf_bases[p].size(); leaf++) {
                                if (leaf < saved_leaf_bases_all_petioles[p].size()) {
                                    phytomer_ptr->leaf_bases[p][leaf] = saved_leaf_bases_all_petioles[p][leaf];
                                }
                            }
                        }
                    }
                }

                // A phytomer written without any <petiole> had its leaves and petioles removed in the saved plant, but it
                // was just rebuilt from the shoot type with a full set of them. Remove them again so the reloaded phytomer
                // matches the saved one; otherwise the rebuilt petioles were drawn in the Context and written to the next
                // file as petioles carrying no leaves, adding petioles on every save/load cycle.
                if (petiole_lengths.empty() && !phytomer_ptr->petiole_length.empty()) {
                    phytomer_ptr->removeLeaf();
                }

                // removeLeaf() keeps the petiole centerlines, and they still orient the next phytomer, child shoots and peduncles at this
                // node. The ones just rebuilt came from a fresh draw of the shoot type's petiole parameters, so put back the saved ones.
                if (shed_petiole_centerline_offsets.size() > phytomer_ptr->petiole_vertices.size()) {
                    helios_runtime_error("ERROR (PlantArchitecture::readPlantStructureXML): A phytomer of shoot " + std::to_string(shootID) + " in '" + filename + "' has " + std::to_string(shed_petiole_centerline_offsets.size()) +
                                         " <shed_petiole> nodes, but its shoot type builds " + std::to_string(phytomer_ptr->petiole_vertices.size()) + " petioles per phytomer. The file does not match the shoot type it names.");
                }
                for (size_t p = 0; p < shed_petiole_centerline_offsets.size(); p++) {
                    if (shed_petiole_centerline_offsets.at(p).empty()) {
                        continue;
                    }
                    const vec3 petiole_base = shoot_ptr->shoot_internode_vertices[phytomer_index_in_shoot].back();
                    std::vector<vec3> &centerline = phytomer_ptr->petiole_vertices.at(p);
                    centerline.clear();
                    for (const vec3 &offset: shed_petiole_centerline_offsets.at(p)) {
                        centerline.push_back(petiole_base + offset);
                    }
                }

                // Delete and recreate leaves with correct petiole/internode axes
                // This is necessary because leaves were created with wrong axes before petiole geometry was restored

                // Step 1: Save object data from existing leaves
                std::vector<std::vector<std::map<std::string, int>>> saved_leaf_data_int;
                std::vector<std::vector<std::map<std::string, uint>>> saved_leaf_data_uint;
                std::vector<std::vector<std::map<std::string, float>>> saved_leaf_data_float;
                std::vector<std::vector<std::map<std::string, double>>> saved_leaf_data_double;
                std::vector<std::vector<std::map<std::string, vec2>>> saved_leaf_data_vec2;
                std::vector<std::vector<std::map<std::string, vec3>>> saved_leaf_data_vec3;
                std::vector<std::vector<std::map<std::string, vec4>>> saved_leaf_data_vec4;
                std::vector<std::vector<std::map<std::string, int2>>> saved_leaf_data_int2;
                std::vector<std::vector<std::map<std::string, int3>>> saved_leaf_data_int3;
                std::vector<std::vector<std::map<std::string, int4>>> saved_leaf_data_int4;
                std::vector<std::vector<std::map<std::string, std::string>>> saved_leaf_data_string;

                saved_leaf_data_int.resize(phytomer_ptr->leaf_objIDs.size());
                saved_leaf_data_uint.resize(phytomer_ptr->leaf_objIDs.size());
                saved_leaf_data_float.resize(phytomer_ptr->leaf_objIDs.size());
                saved_leaf_data_double.resize(phytomer_ptr->leaf_objIDs.size());
                saved_leaf_data_vec2.resize(phytomer_ptr->leaf_objIDs.size());
                saved_leaf_data_vec3.resize(phytomer_ptr->leaf_objIDs.size());
                saved_leaf_data_vec4.resize(phytomer_ptr->leaf_objIDs.size());
                saved_leaf_data_int2.resize(phytomer_ptr->leaf_objIDs.size());
                saved_leaf_data_int3.resize(phytomer_ptr->leaf_objIDs.size());
                saved_leaf_data_int4.resize(phytomer_ptr->leaf_objIDs.size());
                saved_leaf_data_string.resize(phytomer_ptr->leaf_objIDs.size());

                for (int petiole = 0; petiole < phytomer_ptr->leaf_objIDs.size(); petiole++) {
                    saved_leaf_data_int[petiole].resize(phytomer_ptr->leaf_objIDs[petiole].size());
                    saved_leaf_data_uint[petiole].resize(phytomer_ptr->leaf_objIDs[petiole].size());
                    saved_leaf_data_float[petiole].resize(phytomer_ptr->leaf_objIDs[petiole].size());
                    saved_leaf_data_double[petiole].resize(phytomer_ptr->leaf_objIDs[petiole].size());
                    saved_leaf_data_vec2[petiole].resize(phytomer_ptr->leaf_objIDs[petiole].size());
                    saved_leaf_data_vec3[petiole].resize(phytomer_ptr->leaf_objIDs[petiole].size());
                    saved_leaf_data_vec4[petiole].resize(phytomer_ptr->leaf_objIDs[petiole].size());
                    saved_leaf_data_int2[petiole].resize(phytomer_ptr->leaf_objIDs[petiole].size());
                    saved_leaf_data_int3[petiole].resize(phytomer_ptr->leaf_objIDs[petiole].size());
                    saved_leaf_data_int4[petiole].resize(phytomer_ptr->leaf_objIDs[petiole].size());
                    saved_leaf_data_string[petiole].resize(phytomer_ptr->leaf_objIDs[petiole].size());

                    for (int leaf = 0; leaf < phytomer_ptr->leaf_objIDs[petiole].size(); leaf++) {
                        uint objID = phytomer_ptr->leaf_objIDs[petiole][leaf];
                        std::vector<uint> UUIDs = context_ptr->getObjectPrimitiveUUIDs(objID);
                        if (!UUIDs.empty()) {
                            // Get all primitive data labels
                            std::vector<std::string> data_int = context_ptr->listPrimitiveData(UUIDs.front());
                            for (const auto &label: data_int) {
                                HeliosDataType type = context_ptr->getPrimitiveDataType(label.c_str());
                                if (type == HELIOS_TYPE_INT) {
                                    int value;
                                    context_ptr->getPrimitiveData(UUIDs.front(), label.c_str(), value);
                                    saved_leaf_data_int[petiole][leaf][label] = value;
                                } else if (type == HELIOS_TYPE_UINT) {
                                    uint value;
                                    context_ptr->getPrimitiveData(UUIDs.front(), label.c_str(), value);
                                    saved_leaf_data_uint[petiole][leaf][label] = value;
                                } else if (type == HELIOS_TYPE_FLOAT) {
                                    float value;
                                    context_ptr->getPrimitiveData(UUIDs.front(), label.c_str(), value);
                                    saved_leaf_data_float[petiole][leaf][label] = value;
                                } else if (type == HELIOS_TYPE_DOUBLE) {
                                    double value;
                                    context_ptr->getPrimitiveData(UUIDs.front(), label.c_str(), value);
                                    saved_leaf_data_double[petiole][leaf][label] = value;
                                } else if (type == HELIOS_TYPE_VEC2) {
                                    vec2 value;
                                    context_ptr->getPrimitiveData(UUIDs.front(), label.c_str(), value);
                                    saved_leaf_data_vec2[petiole][leaf][label] = value;
                                } else if (type == HELIOS_TYPE_VEC3) {
                                    vec3 value;
                                    context_ptr->getPrimitiveData(UUIDs.front(), label.c_str(), value);
                                    saved_leaf_data_vec3[petiole][leaf][label] = value;
                                } else if (type == HELIOS_TYPE_VEC4) {
                                    vec4 value;
                                    context_ptr->getPrimitiveData(UUIDs.front(), label.c_str(), value);
                                    saved_leaf_data_vec4[petiole][leaf][label] = value;
                                } else if (type == HELIOS_TYPE_INT2) {
                                    int2 value;
                                    context_ptr->getPrimitiveData(UUIDs.front(), label.c_str(), value);
                                    saved_leaf_data_int2[petiole][leaf][label] = value;
                                } else if (type == HELIOS_TYPE_INT3) {
                                    int3 value;
                                    context_ptr->getPrimitiveData(UUIDs.front(), label.c_str(), value);
                                    saved_leaf_data_int3[petiole][leaf][label] = value;
                                } else if (type == HELIOS_TYPE_INT4) {
                                    int4 value;
                                    context_ptr->getPrimitiveData(UUIDs.front(), label.c_str(), value);
                                    saved_leaf_data_int4[petiole][leaf][label] = value;
                                } else if (type == HELIOS_TYPE_STRING) {
                                    std::string value;
                                    context_ptr->getPrimitiveData(UUIDs.front(), label.c_str(), value);
                                    saved_leaf_data_string[petiole][leaf][label] = value;
                                }
                            }
                        }
                    }
                }

                // Step 2: Delete existing leaves and clear data structures
                for (int petiole = 0; petiole < phytomer_ptr->leaf_objIDs.size(); petiole++) {
                    for (uint objID: phytomer_ptr->leaf_objIDs[petiole]) {
                        context_ptr->deleteObject(objID);
                    }
                    phytomer_ptr->leaf_objIDs[petiole].clear();
                    phytomer_ptr->leaf_bases[petiole].clear();
                    phytomer_ptr->leaf_rotation[petiole].clear();
                }

                // Step 3: Recreate leaves using Phytomer constructor logic with corrected axes
                assert(leaf_scale.size() == leaf_pitch.size());
                float leaflet_offset_val = 0.f; // Will be set from saved data if available

                // Create unique leaf prototypes if they don't exist (matching Phytomer constructor)
                // One set per leaflet count present on this phytomer, because a blade is built from its position along
                // the compound leaf and the set built for one count cannot serve a petiole carrying a different number
                // of leaflets. Building only the largest count, as this did, left a shorter petiole of the same
                // phytomer with no set of its own.
                std::set<int> cached_leaflet_counts;
                for (size_t i = 0; i < leaf_scale.size(); i++) {
                    if (!leaf_scale[i].empty()) {
                        cached_leaflet_counts.insert(int(leaf_scale[i].size()));
                    }
                }
                for (const int leaves_per_petiole: cached_leaflet_counts) {
                    assert(phytomer_ptr->phytomer_parameters.leaf.prototype.unique_prototype_identifier != 0);
                    const LeafPrototypeCacheKey leaf_prototype_cache_key = leafPrototypeCacheKey(phytomer_ptr->phytomer_parameters.leaf.prototype, uint(leaves_per_petiole));

                    if (phytomer_ptr->phytomer_parameters.leaf.prototype.unique_prototypes > 0 && this->unique_leaf_prototype_objIDs.find(leaf_prototype_cache_key) == this->unique_leaf_prototype_objIDs.end()) {
                        this->unique_leaf_prototype_objIDs[leaf_prototype_cache_key].resize(phytomer_ptr->phytomer_parameters.leaf.prototype.unique_prototypes);
                        this->unique_leaf_prototype_rest_geometry[leaf_prototype_cache_key].resize(phytomer_ptr->phytomer_parameters.leaf.prototype.unique_prototypes);

                        // Keyed on the prototype identifier and the leaflet count so that this set of blade shapes is
                        // the same one the saved plant was built from. Both here and in the Phytomer constructor the set
                        // is built lazily, at the first phytomer that needs it, but the two arrive there having drawn
                        // different amounts of randomness from the Context -- so drawing the shapes from the shared
                        // stream produced five differently-curved blades on read than on growth, and <leaf_prototype>
                        // then restored each leaf to the right index of the wrong set. The private stream is seeded on
                        // the identifier alone, exactly as the constructor seeds it, so that a set for a given leaflet
                        // count comes out the same whichever counts were built before it.
                        std::minstd_rand0 prototype_generator(phytomer_ptr->phytomer_parameters.leaf.prototype.unique_prototype_identifier);
                        std::minstd_rand0 *context_generator = phytomer_ptr->phytomer_parameters.leaf.prototype.setRandomGenerator(&prototype_generator);

                        for (int prototype = 0; prototype < phytomer_ptr->phytomer_parameters.leaf.prototype.unique_prototypes; prototype++) {
                            for (int leaf = 0; leaf < leaves_per_petiole; leaf++) {
                                float ind_from_tip = float(leaf) - float(leaves_per_petiole - 1) / 2.f;
                                uint objID_leaf = phytomer_ptr->buildLeafPrototype(leaves_per_petiole, ind_from_tip, uint(prototype));
                                if (phytomer_ptr->phytomer_parameters.leaf.prototype.prototype_function == GenericLeafPrototype) {
                                    // A petiolule arrives already labelled "petiolule". Labelling the whole object "leaf" would overwrite that, and the filter below - which gives the
                                    // petiolule the petiole's material, and which downstream code uses to give it the petiole's optical properties rather than the blade's - would then match nothing.
                                    const std::vector<uint> object_UUIDs = context_ptr->getObjectPrimitiveUUIDs(objID_leaf);
                                    const std::vector<uint> labelled_UUIDs = context_ptr->filterPrimitivesByData(object_UUIDs, "object_label", "petiolule");
                                    const std::set<uint> keep_label(labelled_UUIDs.begin(), labelled_UUIDs.end());
                                    std::vector<uint> blade_UUIDs;
                                    blade_UUIDs.reserve(object_UUIDs.size());
                                    for (uint UUID: object_UUIDs) {
                                        if (keep_label.find(UUID) == keep_label.end()) {
                                            blade_UUIDs.push_back(UUID);
                                        }
                                    }
                                    context_ptr->setPrimitiveData(blade_UUIDs, "object_label", "leaf");
                                }
                                this->unique_leaf_prototype_objIDs.at(leaf_prototype_cache_key).at(prototype).push_back(objID_leaf);
                                // Without this the rest-shape cache stayed empty on the reader's path, so
                                // Phytomer::deformLeafUnderSelfWeight() had nothing to deflect from and every leaf of a
                                // reloaded grass came back rigid - sorghum blades were up to 77 degrees away from where
                                // the grown plant had them.
                                this->recordLeafPrototypeRestGeometry(phytomer_ptr->phytomer_parameters.leaf.prototype, leaves_per_petiole, prototype, objID_leaf, phytomer_ptr->leaf_flexibility);
                                std::string leaf_material_name = plant_instances.at(plantID).plant_name + "_" + shoot_type_label + "_leaf";
                                nameOrganMaterials(objID_leaf, leaf_material_name);
                                setLeafRenderingDefaults(objID_leaf);
                                phytomer_ptr->assignPetioluleMaterial(objID_leaf);
                                context_ptr->hideObject(objID_leaf);
                            }
                        }

                        phytomer_ptr->phytomer_parameters.leaf.prototype.setRandomGenerator(context_generator);
                    }
                }

                for (int petiole = 0; petiole < leaf_scale.size(); petiole++) {
                    int leaves_per_petiole = leaf_scale[petiole].size();

                    // Get CORRECT petiole axis (after geometry restoration)
                    vec3 petiole_tip_axis = phytomer_ptr->getPetioleAxisVector(1.f, petiole);

                    // Resize leaf data structures
                    phytomer_ptr->leaf_objIDs[petiole].resize(leaves_per_petiole);
                    phytomer_ptr->leaf_bases[petiole].resize(leaves_per_petiole);
                    phytomer_ptr->leaf_rotation[petiole].resize(leaves_per_petiole);

                    // Recover the mature leaf size from the scale that was written out.
                    // writePlantStructureXML() emits <leaf_scale> as leaf_size_max * current_leaf_scale_factor,
                    // but leaf_size_max was left at the species prototype default on read - typically ~1 m
                    // against a real leaf of ~0.1 m. The next write then emitted that default, and reloading
                    // that file scaled every leaf up by the ratio, compounding on each save/load cycle.
                    // current_leaf_scale_factor was already restored from the file further above.
                    const float current_leaf_scale_factor = phytomer_ptr->current_leaf_scale_factor.at(petiole);
                    if (leaves_per_petiole > 0 && current_leaf_scale_factor <= 0.f) {
                        helios_runtime_error("ERROR (PlantArchitecture::readPlantStructureXML): <current_leaf_scale_factor> for petiole " + std::to_string(petiole) + " of a phytomer in '" + filename + "' is " +
                                             std::to_string(current_leaf_scale_factor) + ", but it must be positive because the mature leaf size is recovered by dividing <leaf_scale> by it. Re-export the plant with a current version of Helios.");
                    }
                    phytomer_ptr->leaf_size_max.at(petiole).resize(leaves_per_petiole);
                    for (int leaf = 0; leaf < leaves_per_petiole; leaf++) {
                        phytomer_ptr->leaf_size_max.at(petiole).at(leaf) = leaf_scale[petiole][leaf] / current_leaf_scale_factor;
                    }
                    // Which prototype each blade came from, and the deflection bookkeeping that goes with it.
                    // Leaving these empty made Phytomer::deformLeafUnderSelfWeight() return immediately, so a
                    // reloaded grass had rigid leaves however flexible its species is.
                    phytomer_ptr->leaf_prototype_index.at(petiole).assign(leaves_per_petiole, -1);
                    phytomer_ptr->leaf_last_deformed_scale.at(petiole).assign(leaves_per_petiole, -1.f);
                    phytomer_ptr->leaf_pose_prescribed.at(petiole).assign(leaves_per_petiole, false);
                    phytomer_ptr->leaf_angle_steering.at(petiole).assign(leaves_per_petiole, Phytomer::LeafAngleSteering());

                    for (int leaf = 0; leaf < leaves_per_petiole; leaf++) {
                        float ind_from_tip = float(leaf) - float(leaves_per_petiole - 1) / 2.f;

                        // Copy leaf from prototype (matching constructor logic)
                        uint objID_leaf;
                        const int saved_prototype = (leaf < int(leaf_prototype[petiole].size())) ? leaf_prototype[petiole][leaf] : -2;
                        if (phytomer_ptr->phytomer_parameters.leaf.prototype.unique_prototypes > 0 && saved_prototype != -1) {
                            // Use the prototype the saved leaf was built from. The species' prototypes are
                            // different shapes, so drawing one at random here - which is what happened before
                            // <leaf_prototype> was written - rebuilt the plant from a different set of blades
                            // than the one saved, leaving every leaf a few degrees off however exactly the rest
                            // of the reconstruction matched. Files written before the tag existed record -1 and
                            // still draw at random, since the information is simply not in them. A leaf recorded with -1 was built from the prototype function instead and is handled below.
                            // Compared as signed: against the unsigned count, an unrecorded index (-2) converted to a huge value and was rejected.
                            if (saved_prototype >= int(phytomer_ptr->phytomer_parameters.leaf.prototype.unique_prototypes)) {
                                helios_runtime_error("ERROR (PlantArchitecture::readPlantStructureXML): <leaf_prototype> in '" + filename + "' is " + std::to_string(saved_prototype) + ", but shoot type '" + shoot_type_label + "' defines only " +
                                                     std::to_string(phytomer_ptr->phytomer_parameters.leaf.prototype.unique_prototypes) + " unique leaf prototypes. The file was written against a different definition of this species.");
                            }
                            int prototype = (saved_prototype >= 0) ? saved_prototype : context_ptr->randu(0, phytomer_ptr->phytomer_parameters.leaf.prototype.unique_prototypes - 1);
                            phytomer_ptr->leaf_prototype_index.at(petiole).at(leaf) = prototype;
                            // The set cached for this petiole's own leaflet count, which was built above. A blade past the end of that set is no longer possible now that the count is part of the cache key,
                            // but the lookup reports it rather than indexing out of range.
                            objID_leaf = context_ptr->copyObject(this->getCachedLeafPrototypeObjID(phytomer_ptr->phytomer_parameters.leaf.prototype, uint(leaves_per_petiole), uint(prototype), uint(leaf),
                                                                                                   "PlantArchitecture::readPlantStructureXML"));
                        } else {
                            // Built from the prototype function: either the species caches no prototypes, or the saved leaf was itself built that way (a <leaf_prototype> of -1, as written for a leaf
                            // rebuilt by setPetioleLeafCount() or setPetioleLeafGeometry(), whose leaflet count may exceed the cache). Such a leaf has no cached rest shape, so its prototype index stays -1.
                            objID_leaf = phytomer_ptr->buildLeafPrototype(leaves_per_petiole, ind_from_tip);
                            phytomer_ptr->recordBuiltLeafShape(objID_leaf);
                            if (phytomer_ptr->phytomer_parameters.leaf.prototype.unique_prototypes > 0) {
                                phytomer_ptr->labelLeafPrototype(objID_leaf);
                                nameOrganMaterials(objID_leaf, plant_instances.at(plantID).plant_name + "_" + shoot_type_label + "_leaf");
                                setLeafRenderingDefaults(objID_leaf);
                            }
                        }

                        // Scale leaf
                        vec3 leaf_scale_vec = leaf_scale[petiole][leaf] * make_vec3(1, 1, 1);
                        context_ptr->scaleObject(objID_leaf, leaf_scale_vec);

                        // Shared with the Phytomer constructor. This was a second copy that implemented only the
                        // offset-leaflet arrangement, so a species whose leaflets all attach at the petiole tip
                        // (leaflet offset of zero, fanned evenly around it) had them stacked on two sides instead
                        // when its plants were reloaded.
                        const float leaflet_offset_clamped = clampOffset(leaves_per_petiole, phytomer_ptr->phytomer_parameters.leaf.leaflet_offset.val());
                        const float compound_rotation = Phytomer::compoundLeafRotation(leaves_per_petiole, leaf, leaflet_offset_clamped);

                        // Apply the saved rotations through the same chain the Phytomer constructor uses, so
                        // that a restored leaf is oriented exactly as a grown one. This code used to be a
                        // second copy of that chain and had drifted from it in three ways: the azimuth of the
                        // petiole was applied with the opposite sign, mirroring every blade about the x axis;
                        // the unifoliate roll was a different formula entirely, described in its own comment as
                        // "simplified"; and the curvature-aware blade-up correction was missing. Together these
                        // left a reloaded cowpea's leaves pointing an average of 60 degrees away from where the
                        // grown plant had them.
                        const float saved_pitch = deg2rad(leaf_pitch[petiole][leaf]);
                        const float saved_yaw = deg2rad(leaf_yaw[petiole][leaf]);
                        const float saved_roll = deg2rad(leaf_roll[petiole][leaf]);

                        // A prescribed leaf is oriented from its angles in its rest frame on the petiole and put back where it was placed, exactly as setPetioleLeafGeometry() posed it on the saved plant.
                        const bool prescribed_pose = leaf < int(leaf_prescribed[petiole].size()) && leaf_prescribed[petiole][leaf];
                        // The leaflets' own offsets go back on the phytomer when every leaflet of the petiole has one, and the terminal's roll, which no saved angle holds, is applied from its.
                        float terminal_roll = 0.f;
                        if (int(leaflet_angle_offset[petiole].size()) == leaves_per_petiole) {
                            if (phytomer_ptr->leaflet_angle_offsets.size() <= size_t(petiole)) {
                                phytomer_ptr->leaflet_angle_offsets.resize(petiole + 1);
                            }
                            phytomer_ptr->leaflet_angle_offsets[petiole] = leaflet_angle_offset[petiole];
                            if (leaves_per_petiole > 1 && ind_from_tip == 0) {
                                terminal_roll = deg2rad(leaflet_angle_offset[petiole][leaf].z);
                            }
                        }
                        phytomer_ptr->orientLeaf(objID_leaf, petiole, leaf, leaves_per_petiole, ind_from_tip, compound_rotation, petiole_tip_axis, saved_roll, saved_pitch, saved_yaw, prescribed_pose, terminal_roll);

                        // Auto-calculate leaf base from petiole geometry (handles compound leaves)
                        vec3 leaf_base = prescribed_pose ? leaf_prescribed_base[petiole][leaf] : phytomer_ptr->petiole_vertices[petiole].back(); // Default: petiole tip

                        // Use the enclosing leaves_per_petiole, taken from the number of <leaf_scale> entries
                        // in the file. Re-drawing it from the shoot type's RandomParameter here could return a
                        // different count than the one the leaves were just built from, which placed the
                        // leaflets of a compound leaf as though it were unifoliate and vice versa.
                        float leaflet_offset_val = clampOffset(leaves_per_petiole, phytomer_ptr->phytomer_parameters.leaf.leaflet_offset.val());

                        if (!prescribed_pose && leaves_per_petiole > 1 && leaflet_offset_val > 0) {
                            // Compound leaf: calculate lateral leaflet positions along petiole
                            int ind_from_tip = leaf - int(floor(float(leaves_per_petiole - 1) / 2.f));
                            if (ind_from_tip != 0) { // Terminal leaflet stays at tip
                                float offset = (fabs(ind_from_tip) - 0.5f) * leaflet_offset_val * phytomer_ptr->phytomer_parameters.petiole.length.val();
                                leaf_base = PlantArchitecture::interpolateTube(phytomer_ptr->petiole_vertices[petiole], 1.f - offset / phytomer_ptr->phytomer_parameters.petiole.length.val());
                            }
                        }
                        context_ptr->translateObject(objID_leaf, leaf_base);
                        if (leaf < int(leaf_stalk_placed[petiole].size()) && leaf_stalk_placed[petiole][leaf]) {
                            phytomer_ptr->placeLeafStalk(objID_leaf, uint(petiole), leaf_stalk_base[petiole][leaf], leaf_scale[petiole][leaf]);
                        }

                        phytomer_ptr->leaf_objIDs[petiole][leaf] = objID_leaf;
                        phytomer_ptr->leaf_bases[petiole][leaf] = leaf_base;
                        phytomer_ptr->leaf_pose_prescribed.at(petiole).at(leaf) = prescribed_pose;

                        // A leaf saved after being reshaped in place is reshaped again to the saved shape, starting from the prototype it was rebuilt from above.
                        if (leaf < int(leaf_reshaped[petiole].size()) && leaf_reshaped[petiole][leaf]) {
                            const LeafShapeValues &saved_shape = leaf_reshaped_shape[petiole][leaf];
                            LeafShapeValues shape = phytomer_ptr->getLeafShape(uint(petiole), uint(leaf));
                            shape.aspect_ratio = saved_shape.aspect_ratio;
                            shape.midrib_fold_fraction = saved_shape.midrib_fold_fraction;
                            shape.longitudinal_curvature = saved_shape.longitudinal_curvature;
                            shape.longitudinal_curvature_exponent = saved_shape.longitudinal_curvature_exponent;
                            shape.lateral_curvature = saved_shape.lateral_curvature;
                            shape.petiole_roll = saved_shape.petiole_roll;
                            shape.wave_period = saved_shape.wave_period;
                            shape.wave_amplitude = saved_shape.wave_amplitude;
                            shape.roll_fraction = saved_shape.roll_fraction;
                            shape.sweep_curvature = saved_shape.sweep_curvature;
                            shape.subdivisions_y = saved_shape.subdivisions_y;
                            phytomer_ptr->reshapeLeaf(uint(petiole), uint(leaf), shape);
                        }

                        // Droop as saved, then the midrib, which records whether the blade drooped before it
                        if (leaf < int(leaf_droops[petiole].size()) && leaf_droops[petiole][leaf] >= 0) {
                            phytomer_ptr->setLeafDroop(uint(petiole), uint(leaf), leaf_droops[petiole][leaf] == 1);
                        }
                        if (leaf < int(leaf_midrib_stations[petiole].size()) && !leaf_midrib_stations[petiole][leaf].empty()) {
                            // The stations are in the leaf's own frame; the rebuilt leaf's matrix carries them to where it now is
                            float transform[16];
                            context_ptr->getObjectTransformationMatrix(phytomer_ptr->leaf_objIDs[petiole][leaf], transform);
                            std::vector<vec3> midrib_world;
                            midrib_world.reserve(leaf_midrib_stations[petiole][leaf].size());
                            for (const vec3 &p: leaf_midrib_stations[petiole][leaf]) {
                                midrib_world.push_back(make_vec3(transform[0] * p.x + transform[1] * p.y + transform[2] * p.z + transform[3], transform[4] * p.x + transform[5] * p.y + transform[6] * p.z + transform[7],
                                                                 transform[8] * p.x + transform[9] * p.y + transform[10] * p.z + transform[11]));
                            }
                            phytomer_ptr->setLeafMidrib(uint(petiole), uint(leaf), midrib_world, leaf_midrib_rolls[petiole][leaf]);
                        }

                        // The blade is placed at its rest shape above, exactly as the Phytomer constructor
                        // places it. During growth the droop is then applied by setLeafScaleFraction() on every
                        // timestep, which the reader does not go through, so without this call a reloaded plant
                        // of a flexible species kept undrooped leaves.
                        phytomer_ptr->deformLeafUnderSelfWeight(petiole, leaf);
                    }

                    // The petiole was rebuilt above at its rest shape and its leaves placed on it, so the bend it had under its leaflets' weight is re-applied here for the same reason as the blade droop.
                    phytomer_ptr->bendPetioleUnderLeafWeight(uint(petiole));
                }

                // Step 4: Restore saved object data
                for (int petiole = 0; petiole < phytomer_ptr->leaf_objIDs.size(); petiole++) {
                    for (int leaf = 0; leaf < phytomer_ptr->leaf_objIDs[petiole].size(); leaf++) {
                        // A petiole restored with more leaves than the phytomer was constructed with has no saved data for the extra ones.
                        if (petiole >= saved_leaf_data_int.size() || leaf >= saved_leaf_data_int[petiole].size()) {
                            continue;
                        }
                        uint objID = phytomer_ptr->leaf_objIDs[petiole][leaf];
                        std::vector<uint> UUIDs = context_ptr->getObjectPrimitiveUUIDs(objID);

                        for (const auto &pair: saved_leaf_data_int[petiole][leaf]) {
                            context_ptr->setPrimitiveData(UUIDs, pair.first.c_str(), pair.second);
                        }
                        for (const auto &pair: saved_leaf_data_uint[petiole][leaf]) {
                            context_ptr->setPrimitiveData(UUIDs, pair.first.c_str(), pair.second);
                        }
                        for (const auto &pair: saved_leaf_data_float[petiole][leaf]) {
                            context_ptr->setPrimitiveData(UUIDs, pair.first.c_str(), pair.second);
                        }
                        for (const auto &pair: saved_leaf_data_double[petiole][leaf]) {
                            context_ptr->setPrimitiveData(UUIDs, pair.first.c_str(), pair.second);
                        }
                        for (const auto &pair: saved_leaf_data_vec2[petiole][leaf]) {
                            context_ptr->setPrimitiveData(UUIDs, pair.first.c_str(), pair.second);
                        }
                        for (const auto &pair: saved_leaf_data_vec3[petiole][leaf]) {
                            context_ptr->setPrimitiveData(UUIDs, pair.first.c_str(), pair.second);
                        }
                        for (const auto &pair: saved_leaf_data_vec4[petiole][leaf]) {
                            context_ptr->setPrimitiveData(UUIDs, pair.first.c_str(), pair.second);
                        }
                        for (const auto &pair: saved_leaf_data_int2[petiole][leaf]) {
                            context_ptr->setPrimitiveData(UUIDs, pair.first.c_str(), pair.second);
                        }
                        for (const auto &pair: saved_leaf_data_int3[petiole][leaf]) {
                            context_ptr->setPrimitiveData(UUIDs, pair.first.c_str(), pair.second);
                        }
                        for (const auto &pair: saved_leaf_data_int4[petiole][leaf]) {
                            context_ptr->setPrimitiveData(UUIDs, pair.first.c_str(), pair.second);
                        }
                        for (const auto &pair: saved_leaf_data_string[petiole][leaf]) {
                            // The saved data was read from a single blade primitive, and the rebuilt leaf is already labelled primitive by primitive: writing the blade's
                            // label onto every primitive would turn its petiolule into blade.
                            if (pair.first == "object_label") {
                                continue;
                            }
                            context_ptr->setPrimitiveData(UUIDs, pair.first.c_str(), pair.second);
                        }
                    }
                }

                // Apply floral bud data
                if (floral_bud_data.empty()) {
                    // The phytomer was constructed from the shoot type, which may have given it floral buds
                    // that the saved plant does not have. Leaving them in place made the next write emit buds
                    // that were never in the original file.
                    phytomer_ptr->floral_buds.clear();
                } else if (petiole_floral_bud_entries > phytomer_ptr->petiole_vertices.size()) {
                    helios_runtime_error("ERROR (PlantArchitecture::readPlantStructureXML): A phytomer of shoot " + std::to_string(shootID) + " in '" + filename + "' has floral buds on " + std::to_string(petiole_floral_bud_entries) +
                                         " petioles, but its shoot type builds " + std::to_string(phytomer_ptr->petiole_vertices.size()) + " petioles per phytomer. The file does not match the shoot type it names.");
                } else {
                    // Checked against petiole_vertices rather than petiole_length: Phytomer::removeLeaf() clears the petiole
                    // scalars of a phytomer whose leaves were removed but keeps its petiole centerlines, and the axillary
                    // floral buds such a phytomer still carries are attached at the base of those centerlines.
                    // Ensure the floral_buds vector is properly sized
                    phytomer_ptr->floral_buds.resize(floral_bud_data.size());
                    // Peduncle storage is indexed like floral_buds, and was only sized for the petioles when the phytomer was built.
                    if (phytomer_ptr->peduncle_length.size() < floral_bud_data.size()) {
                        phytomer_ptr->peduncle_vertices.resize(floral_bud_data.size());
                        phytomer_ptr->peduncle_radii.resize(floral_bud_data.size());
                        phytomer_ptr->peduncle_length.resize(floral_bud_data.size());
                        phytomer_ptr->peduncle_radius.resize(floral_bud_data.size());
                        phytomer_ptr->peduncle_pitch.resize(floral_bud_data.size());
                        phytomer_ptr->peduncle_curvature.resize(floral_bud_data.size());
                        phytomer_ptr->peduncle_roll.resize(floral_bud_data.size());
                        phytomer_ptr->peduncle_yaw.resize(floral_bud_data.size());
                    }

                    for (size_t petiole = 0; petiole < floral_bud_data.size(); petiole++) {
                        phytomer_ptr->floral_buds.at(petiole).resize(floral_bud_data.at(petiole).size());

                        for (size_t bud = 0; bud < floral_bud_data.at(petiole).size(); bud++) {
                            const FloralBudData &fbud_data = floral_bud_data.at(petiole).at(bud);

                            // Create and populate FloralBud struct
                            FloralBud &fbud = phytomer_ptr->floral_buds.at(petiole).at(bud);
                            // Note: Do NOT set fbud.state here - setFloralBudState() will set it and create geometry
                            fbud.parent_index = fbud_data.parent_index;
                            fbud.bud_index = fbud_data.bud_index;
                            fbud.isterminal = fbud_data.is_terminal;
                            if (fbud_data.current_fruit_scale_factor <= 0.f || fbud_data.current_fruit_scale_factor > 1.f) {
                                helios_runtime_error("ERROR (PlantArchitecture::readPlantStructureXML): <current_fruit_scale_factor> in '" + filename + "' is " + std::to_string(fbud_data.current_fruit_scale_factor) +
                                                     ", but it must be greater than zero and no greater than one. It is the fraction of its mature size that the fruit has reached.");
                            }
                            fbud.current_fruit_scale_factor = fbud_data.current_fruit_scale_factor;

                            // Auto-calculate floral bud base_position and base_rotation from parent geometry
                            // Position: terminal buds attach at internode tip, axillary buds at petiole base
                            // Rotation: computed from bud_index and number of buds (matches growth algorithm)
                            if (fbud.isterminal || petiole >= petiole_floral_bud_entries) {
                                // Terminal buds, and the axillary buds of a phytomer with no petioles, attach at the tip of this phytomer's internode
                                fbud.base_position = phytomer_ptr->parent_shoot_ptr->shoot_internode_vertices.at(phytomer_index_in_shoot).back();
                            } else {
                                // Axillary buds attach at the base of the parent petiole (petiole_floral_bud_entries was checked against petiole_vertices above)
                                fbud.base_position = phytomer_ptr->petiole_vertices.at(petiole).front();
                            }

                            // Auto-calculate base_rotation from bud configuration
                            // Rotation depends on bud_index and total number of buds per petiole/shoot
                            // Shoot::addTerminalFloralBud() spaces a shoot's terminal buds by how many it made, and holds each in an entry of its own.
                            const uint Nbuds = fbud.isterminal ? static_cast<uint>(terminal_floral_bud_count) : static_cast<uint>(floral_bud_data.at(petiole).size());
                            if (fbud.isterminal) {
                                // Terminal bud rotation formula (from PlantArchitecture.cpp:1243-1249)
                                float pitch_adjustment = (Nbuds > 1) ? deg2rad(30.f) : 0.f;
                                float yaw_adjustment = static_cast<float>(fbud.bud_index) * 2.f * M_PI / float(Nbuds);
                                fbud.base_rotation = make_AxisRotation(pitch_adjustment, yaw_adjustment, 0.f);
                            } else {
                                // Axillary bud rotation formula (from PlantArchitecture.cpp:1904-1906)
                                float pitch_adjustment = static_cast<float>(fbud.bud_index) * 0.1f * M_PI / float(Nbuds);
                                float yaw_adjustment = -0.25f * M_PI + static_cast<float>(fbud.bud_index) * 0.5f * M_PI / float(Nbuds);
                                fbud.base_rotation = make_AxisRotation(pitch_adjustment, yaw_adjustment, 0.f);
                            }

                            // Set the floral bud state to trigger geometry creation
                            // This will call updateInflorescence() which uses prototype functions from shoot parameters
                            // Only rebuild geometry if the shoot has prototype functions defined
                            BudState desired_state = static_cast<BudState>(fbud_data.bud_state);

                            if (desired_state != BUD_DORMANT && desired_state != BUD_DEAD && desired_state != BUD_ACTIVE) {
                                // Apply saved peduncle parameters before creating geometry
                                if (fbud_data.peduncle_length >= 0) {
                                    phytomer_ptr->phytomer_parameters.peduncle.length = fbud_data.peduncle_length;
                                }
                                if (fbud_data.peduncle_radius >= 0) {
                                    phytomer_ptr->phytomer_parameters.peduncle.radius = fbud_data.peduncle_radius;
                                }
                                if (fbud_data.peduncle_pitch != 0) {
                                    phytomer_ptr->phytomer_parameters.peduncle.pitch = fbud_data.peduncle_pitch;
                                }
                                if (fbud_data.peduncle_roll != 0) {
                                    phytomer_ptr->phytomer_parameters.peduncle.roll = fbud_data.peduncle_roll;
                                }
                                phytomer_ptr->phytomer_parameters.peduncle.yaw = fbud_data.peduncle_yaw;
                                if (fbud_data.peduncle_curvature != 0) {
                                    phytomer_ptr->phytomer_parameters.peduncle.curvature = fbud_data.peduncle_curvature;
                                }

                                // Apply saved inflorescence parameters before creating geometry
                                if (fbud_data.flower_offset >= 0) {
                                    phytomer_ptr->phytomer_parameters.inflorescence.flower_offset = fbud_data.flower_offset;
                                }

                                if ((desired_state == BUD_FLOWER_CLOSED || desired_state == BUD_FLOWER_OPEN) && phytomer_ptr->phytomer_parameters.inflorescence.flower_prototype_function != nullptr) {
                                    FloralBud &fbud = phytomer_ptr->floral_buds.at(petiole).at(bud);

                                    // Manually set up floral bud state without calling updateInflorescence
                                    context_ptr->deleteObject(fbud.inflorescence_objIDs);
                                    fbud.inflorescence_objIDs.clear();
                                    fbud.inflorescence_bases.clear();
                                    fbud.inflorescence_rotation.clear();

                                    if (phytomer_ptr->build_context_geometry_peduncle) {
                                        context_ptr->deleteObject(fbud.peduncle_objIDs);
                                        fbud.peduncle_objIDs.clear();
                                    }

                                    // Set the state without calling updateInflorescence
                                    fbud.state = desired_state;
                                    fbud.time_counter = 0;

                                    // --- PEDUNCLE GEOMETRY RECONSTRUCTION ---
                                    if (fbud_data.peduncle_length > 0 && fbud_data.peduncle_radius > 0) {

                                        // Compute number of segments
                                        uint Ndiv_peduncle_length = std::max(uint(1), phytomer_ptr->phytomer_parameters.peduncle.length_segments);
                                        uint Ndiv_peduncle_radius = std::max(uint(3), phytomer_ptr->phytomer_parameters.peduncle.radial_subdivisions);

                                        // Initialize arrays
                                        std::vector<vec3> peduncle_vertices_computed(Ndiv_peduncle_length + 1);
                                        std::vector<float> peduncle_radii_computed(Ndiv_peduncle_length + 1);

                                        // Set base position and radius
                                        peduncle_vertices_computed.at(0) = fbud.base_position;
                                        peduncle_radii_computed.at(0) = fbud_data.peduncle_radius;

                                        float dr_peduncle = fbud_data.peduncle_length / float(Ndiv_peduncle_length);

                                        // Compute peduncle axis from parameters
                                        vec3 peduncle_axis_computed;
                                        vec3 peduncle_rotation_axis_computed;

                                        recomputePeduncleOrientationVectors(phytomer_ptr, fbud.parent_index, phytomer_index_in_shoot, deg2rad(fbud_data.peduncle_pitch), deg2rad(fbud_data.peduncle_roll), deg2rad(fbud_data.peduncle_yaw), fbud.base_rotation, peduncle_axis_computed,
                                                                            peduncle_rotation_axis_computed);

                                        // Use computed value for reconstruction
                                        vec3 peduncle_axis_actual = peduncle_axis_computed;

                                        // Generate vertices with peduncle curvature algorithm
                                        for (int i = 1; i <= Ndiv_peduncle_length; i++) {
                                            peduncle_axis_actual = Phytomer::bendPeduncleAxis(peduncle_axis_actual, fbud_data.peduncle_curvature, dr_peduncle);

                                            peduncle_vertices_computed.at(i) = peduncle_vertices_computed.at(i - 1) + dr_peduncle * peduncle_axis_actual;
                                            peduncle_radii_computed.at(i) = fbud_data.peduncle_radius;
                                        }

                                        // Store computed geometry
                                        if (petiole < phytomer_ptr->peduncle_vertices.size()) {
                                            if (phytomer_ptr->peduncle_vertices.at(petiole).size() <= bud) {
                                                phytomer_ptr->peduncle_vertices.at(petiole).resize(bud + 1);
                                                phytomer_ptr->peduncle_radii.at(petiole).resize(bud + 1);
                                            }
                                            phytomer_ptr->peduncle_vertices.at(petiole).at(bud) = peduncle_vertices_computed;
                                            phytomer_ptr->peduncle_radii.at(petiole).at(bud) = peduncle_radii_computed;
                                        }

                                        // Store the scalar parameters the peduncle was just rebuilt from. Only the
                                        // vertices were being restored, so writePlantStructureXML() fell through to
                                        // its "stored values not available" branch and emitted a fresh random draw
                                        // for length, radius, pitch, curvature and roll - giving a different peduncle
                                        // on every re-export.
                                        if (petiole < phytomer_ptr->peduncle_length.size()) {
                                            if (phytomer_ptr->peduncle_length.at(petiole).size() <= bud) {
                                                phytomer_ptr->peduncle_length.at(petiole).resize(bud + 1);
                                                phytomer_ptr->peduncle_radius.at(petiole).resize(bud + 1);
                                                phytomer_ptr->peduncle_pitch.at(petiole).resize(bud + 1);
                                                phytomer_ptr->peduncle_curvature.at(petiole).resize(bud + 1);
                                                phytomer_ptr->peduncle_roll.at(petiole).resize(bud + 1);
                                                phytomer_ptr->peduncle_yaw.at(petiole).resize(bud + 1);
                                            }
                                            phytomer_ptr->peduncle_length.at(petiole).at(bud) = fbud_data.peduncle_length;
                                            phytomer_ptr->peduncle_radius.at(petiole).at(bud) = fbud_data.peduncle_radius;
                                            phytomer_ptr->peduncle_pitch.at(petiole).at(bud) = fbud_data.peduncle_pitch;
                                            phytomer_ptr->peduncle_curvature.at(petiole).at(bud) = fbud_data.peduncle_curvature;
                                            phytomer_ptr->peduncle_roll.at(petiole).at(bud) = fbud_data.peduncle_roll;
                                            phytomer_ptr->peduncle_yaw.at(petiole).at(bud) = fbud_data.peduncle_yaw;
                                        }

                                        // Rebuild Context geometry with COMPUTED vertices/radii
                                        if (phytomer_ptr->build_context_geometry_peduncle) {
                                            const std::vector<RGBcolor> colors = phytomer_ptr->getPeduncleNodeColors(peduncle_vertices_computed.size());
                                            fbud.peduncle_objIDs.push_back(context_ptr->addTubeObject(Ndiv_peduncle_radius, peduncle_vertices_computed, peduncle_radii_computed, colors));
                                            context_ptr->setPrimitiveData(context_ptr->getObjectPrimitiveUUIDs(fbud.peduncle_objIDs.back()), "object_label", "peduncle");
                                            std::string peduncle_material_name = plant_instances.at(plantID).plant_name + "_" + shoot_type_label + "_peduncle";
                                            nameOrganMaterials(fbud.peduncle_objIDs.back(), peduncle_material_name);
                                        }
                                    }

                                    // Restore flower geometry using saved rotations (base positions auto-computed)
                                    if (!fbud_data.flower_rotations.empty()) {

                                        // Ensure prototype maps are initialized before creating geometry
                                        ensureInflorescencePrototypesInitialized(phytomer_ptr->phytomer_parameters, plantID);

                                        for (size_t i = 0; i < fbud_data.flower_rotations.size(); i++) {
                                            // Get saved base if available (for backward compatibility), otherwise will compute
                                            vec3 flower_base_saved = (i < fbud_data.inflorescence_bases_saved.size()) ? fbud_data.inflorescence_bases_saved.at(i) : make_vec3(0, 0, 0);
                                            float saved_pitch = deg2rad(fbud_data.flower_rotations.at(i).pitch);
                                            float saved_yaw = deg2rad(fbud_data.flower_rotations.at(i).yaw);
                                            float saved_roll = deg2rad(fbud_data.flower_rotations.at(i).roll);
                                            float saved_azimuth = deg2rad(fbud_data.flower_rotations.at(i).azimuth);

                                            // Compute flower base position from parameters
                                            int flowers_per_peduncle = fbud_data.flower_rotations.size();
                                            int petioles_per_internode = phytomer_ptr->phytomer_parameters.petiole.petioles_per_internode;

                                            // Clamp offset and compute position
                                            float flower_offset_clamped = clampFlowerOffset(flowers_per_peduncle, uint(petioles_per_internode), fbud_data.flower_offset);
                                            float ind_from_tip_computed = inflorescencePositionFromTip(int(i), flowers_per_peduncle, uint(petioles_per_internode));

                                            // Default position: peduncle tip
                                            vec3 flower_base_computed = phytomer_ptr->peduncle_vertices.at(petiole).at(bud).back();

                                            // Compute position along peduncle if offset is non-zero
                                            if (flowers_per_peduncle > 1 && flower_offset_clamped > 0) {
                                                if (ind_from_tip_computed != 0) {
                                                    float offset_computed = (ind_from_tip_computed - 0.5f) * flower_offset_clamped * fbud_data.peduncle_length;
                                                    float frac_computed = 1.0f;
                                                    if (fbud_data.peduncle_length > 0) {
                                                        frac_computed = 1.f - offset_computed / fbud_data.peduncle_length;
                                                    }
                                                    flower_base_computed = interpolateTube(phytomer_ptr->peduncle_vertices.at(petiole).at(bud), frac_computed);
                                                }
                                            }

                                            // Recalculate peduncle_axis from saved peduncle geometry and flower position
                                            float flower_offset_val = clampFlowerOffset(flowers_per_peduncle, uint(petioles_per_internode), fbud_data.flower_offset);

                                            float ind_from_tip = inflorescencePositionFromTip(int(i), flowers_per_peduncle, uint(petioles_per_internode));
                                            float frac = 1.0f;
                                            if (flowers_per_peduncle > 1 && flower_offset_val > 0 && ind_from_tip != 0) {
                                                float offset = (ind_from_tip - 0.5f) * flower_offset_val * fbud_data.peduncle_length;
                                                if (fbud_data.peduncle_length > 0) {
                                                    frac = 1.f - offset / fbud_data.peduncle_length;
                                                }
                                            }
                                            vec3 recalculated_peduncle_axis = phytomer_ptr->getAxisVector(frac, phytomer_ptr->peduncle_vertices.at(petiole).at(bud));

                                            // Use individual base scale if available, otherwise use default parameter
                                            float scale_factor;
                                            if (i < fbud_data.flower_base_scales.size() && fbud_data.flower_base_scales.at(i) >= 0) {
                                                scale_factor = fbud_data.flower_base_scales.at(i);
                                            } else {
                                                scale_factor = phytomer_ptr->phytomer_parameters.inflorescence.flower_prototype_scale.val();
                                            }

                                            // Determine if flower is open
                                            bool is_open_flower = (desired_state == BUD_FLOWER_OPEN);

                                            // Create flower geometry with computed base, saved rotations, and recalculated peduncle axis
                                            phytomer_ptr->createInflorescenceGeometry(fbud, flower_base_computed, recalculated_peduncle_axis, saved_pitch, saved_roll, saved_azimuth, saved_yaw, scale_factor, is_open_flower, fbud_data.flower_rotations.at(i).gravity_fraction);
                                        }
                                    }

                                } else if (desired_state == BUD_FRUITING && phytomer_ptr->phytomer_parameters.inflorescence.fruit_prototype_function != nullptr) {
                                    FloralBud &fbud = phytomer_ptr->floral_buds.at(petiole).at(bud);

                                    // Manually set up floral bud state without calling updateInflorescence
                                    context_ptr->deleteObject(fbud.inflorescence_objIDs);
                                    fbud.inflorescence_objIDs.clear();
                                    fbud.inflorescence_bases.clear();
                                    fbud.inflorescence_rotation.clear();

                                    if (phytomer_ptr->build_context_geometry_peduncle) {
                                        context_ptr->deleteObject(fbud.peduncle_objIDs);
                                        fbud.peduncle_objIDs.clear();
                                    }

                                    fbud.state = desired_state;
                                    fbud.time_counter = 0;

                                    // --- PEDUNCLE GEOMETRY RECONSTRUCTION ---
                                    if (fbud_data.peduncle_length > 0 && fbud_data.peduncle_radius > 0) {

                                        // Compute number of segments
                                        uint Ndiv_peduncle_length = std::max(uint(1), phytomer_ptr->phytomer_parameters.peduncle.length_segments);
                                        uint Ndiv_peduncle_radius = std::max(uint(3), phytomer_ptr->phytomer_parameters.peduncle.radial_subdivisions);

                                        // Initialize arrays
                                        std::vector<vec3> peduncle_vertices_computed(Ndiv_peduncle_length + 1);
                                        std::vector<float> peduncle_radii_computed(Ndiv_peduncle_length + 1);

                                        // Set base position and radius
                                        peduncle_vertices_computed.at(0) = fbud.base_position;
                                        peduncle_radii_computed.at(0) = fbud_data.peduncle_radius;

                                        float dr_peduncle = fbud_data.peduncle_length / float(Ndiv_peduncle_length);

                                        // Compute peduncle axis from parameters
                                        vec3 peduncle_axis_computed;
                                        vec3 peduncle_rotation_axis_computed;

                                        recomputePeduncleOrientationVectors(phytomer_ptr, fbud.parent_index, phytomer_index_in_shoot, deg2rad(fbud_data.peduncle_pitch), deg2rad(fbud_data.peduncle_roll), deg2rad(fbud_data.peduncle_yaw), fbud.base_rotation, peduncle_axis_computed,
                                                                            peduncle_rotation_axis_computed);

                                        // Use computed value for reconstruction
                                        vec3 peduncle_axis_actual = peduncle_axis_computed;

                                        // Generate vertices with peduncle curvature algorithm
                                        for (int i = 1; i <= Ndiv_peduncle_length; i++) {
                                            peduncle_axis_actual = Phytomer::bendPeduncleAxis(peduncle_axis_actual, fbud_data.peduncle_curvature, dr_peduncle);

                                            peduncle_vertices_computed.at(i) = peduncle_vertices_computed.at(i - 1) + dr_peduncle * peduncle_axis_actual;
                                            peduncle_radii_computed.at(i) = fbud_data.peduncle_radius;
                                        }

                                        // Store computed geometry
                                        if (petiole < phytomer_ptr->peduncle_vertices.size()) {
                                            if (phytomer_ptr->peduncle_vertices.at(petiole).size() <= bud) {
                                                phytomer_ptr->peduncle_vertices.at(petiole).resize(bud + 1);
                                                phytomer_ptr->peduncle_radii.at(petiole).resize(bud + 1);
                                            }
                                            phytomer_ptr->peduncle_vertices.at(petiole).at(bud) = peduncle_vertices_computed;
                                            phytomer_ptr->peduncle_radii.at(petiole).at(bud) = peduncle_radii_computed;
                                        }

                                        // Store the scalar parameters the peduncle was just rebuilt from. Only the
                                        // vertices were being restored, so writePlantStructureXML() fell through to
                                        // its "stored values not available" branch and emitted a fresh random draw
                                        // for length, radius, pitch, curvature and roll - giving a different peduncle
                                        // on every re-export.
                                        if (petiole < phytomer_ptr->peduncle_length.size()) {
                                            if (phytomer_ptr->peduncle_length.at(petiole).size() <= bud) {
                                                phytomer_ptr->peduncle_length.at(petiole).resize(bud + 1);
                                                phytomer_ptr->peduncle_radius.at(petiole).resize(bud + 1);
                                                phytomer_ptr->peduncle_pitch.at(petiole).resize(bud + 1);
                                                phytomer_ptr->peduncle_curvature.at(petiole).resize(bud + 1);
                                                phytomer_ptr->peduncle_roll.at(petiole).resize(bud + 1);
                                                phytomer_ptr->peduncle_yaw.at(petiole).resize(bud + 1);
                                            }
                                            phytomer_ptr->peduncle_length.at(petiole).at(bud) = fbud_data.peduncle_length;
                                            phytomer_ptr->peduncle_radius.at(petiole).at(bud) = fbud_data.peduncle_radius;
                                            phytomer_ptr->peduncle_pitch.at(petiole).at(bud) = fbud_data.peduncle_pitch;
                                            phytomer_ptr->peduncle_curvature.at(petiole).at(bud) = fbud_data.peduncle_curvature;
                                            phytomer_ptr->peduncle_roll.at(petiole).at(bud) = fbud_data.peduncle_roll;
                                            phytomer_ptr->peduncle_yaw.at(petiole).at(bud) = fbud_data.peduncle_yaw;
                                        }

                                        // Rebuild Context geometry with COMPUTED vertices/radii
                                        if (phytomer_ptr->build_context_geometry_peduncle) {
                                            const std::vector<RGBcolor> colors = phytomer_ptr->getPeduncleNodeColors(peduncle_vertices_computed.size());
                                            fbud.peduncle_objIDs.push_back(context_ptr->addTubeObject(Ndiv_peduncle_radius, peduncle_vertices_computed, peduncle_radii_computed, colors));
                                            context_ptr->setPrimitiveData(context_ptr->getObjectPrimitiveUUIDs(fbud.peduncle_objIDs.back()), "object_label", "peduncle");
                                            std::string peduncle_material_name = plant_instances.at(plantID).plant_name + "_" + shoot_type_label + "_peduncle";
                                            nameOrganMaterials(fbud.peduncle_objIDs.back(), peduncle_material_name);
                                        }
                                    }

                                    // Restore fruit geometry using saved rotations (base positions auto-computed)
                                    if (!fbud_data.flower_rotations.empty()) {

                                        // Ensure prototype maps are initialized before creating geometry
                                        ensureInflorescencePrototypesInitialized(phytomer_ptr->phytomer_parameters, plantID);

                                        for (size_t i = 0; i < fbud_data.flower_rotations.size(); i++) {
                                            // Get saved base if available (for backward compatibility), otherwise will compute
                                            vec3 fruit_base_saved = (i < fbud_data.inflorescence_bases_saved.size()) ? fbud_data.inflorescence_bases_saved.at(i) : make_vec3(0, 0, 0);
                                            float saved_pitch = deg2rad(fbud_data.flower_rotations.at(i).pitch);
                                            float saved_yaw = deg2rad(fbud_data.flower_rotations.at(i).yaw);
                                            float saved_roll = deg2rad(fbud_data.flower_rotations.at(i).roll);
                                            float saved_azimuth = deg2rad(fbud_data.flower_rotations.at(i).azimuth);

                                            // Compute fruit base position from parameters
                                            int flowers_per_peduncle = fbud_data.flower_rotations.size();
                                            int petioles_per_internode = phytomer_ptr->phytomer_parameters.petiole.petioles_per_internode;

                                            // Clamp offset and compute position
                                            float flower_offset_clamped = clampFlowerOffset(flowers_per_peduncle, uint(petioles_per_internode), fbud_data.flower_offset);
                                            float ind_from_tip_computed = inflorescencePositionFromTip(int(i), flowers_per_peduncle, uint(petioles_per_internode));

                                            // Default position: peduncle tip
                                            vec3 fruit_base_computed = phytomer_ptr->peduncle_vertices.at(petiole).at(bud).back();

                                            // Compute position along peduncle if offset is non-zero
                                            if (flowers_per_peduncle > 1 && flower_offset_clamped > 0) {
                                                if (ind_from_tip_computed != 0) {
                                                    float offset_computed = (ind_from_tip_computed - 0.5f) * flower_offset_clamped * fbud_data.peduncle_length;
                                                    float frac_computed = 1.0f;
                                                    if (fbud_data.peduncle_length > 0) {
                                                        frac_computed = 1.f - offset_computed / fbud_data.peduncle_length;
                                                    }
                                                    fruit_base_computed = interpolateTube(phytomer_ptr->peduncle_vertices.at(petiole).at(bud), frac_computed);
                                                }
                                            }

                                            // Verification complete - computation matches saved values within tolerance
                                            // (Verification code removed after Phase 1 testing confirmed correctness)

                                            // Recalculate peduncle_axis from saved peduncle geometry and fruit position
                                            float flower_offset_val = clampFlowerOffset(flowers_per_peduncle, uint(petioles_per_internode), fbud_data.flower_offset);

                                            float ind_from_tip = inflorescencePositionFromTip(int(i), flowers_per_peduncle, uint(petioles_per_internode));
                                            float frac = 1.0f;
                                            if (flowers_per_peduncle > 1 && flower_offset_val > 0 && ind_from_tip != 0) {
                                                float offset = (ind_from_tip - 0.5f) * flower_offset_val * fbud_data.peduncle_length;
                                                if (fbud_data.peduncle_length > 0) {
                                                    frac = 1.f - offset / fbud_data.peduncle_length;
                                                }
                                            }
                                            vec3 recalculated_peduncle_axis = phytomer_ptr->getAxisVector(frac, phytomer_ptr->peduncle_vertices.at(petiole).at(bud));

                                            // <flower_base_scale> holds the mature prototype scale; the growth
                                            // fraction is a separate factor applied on top of it, exactly as during
                                            // growth. Passing the product as the base scale instead made
                                            // createInflorescenceGeometry() record base * fraction in
                                            // inflorescence_base_scales, which the next write emitted as
                                            // <flower_base_scale>. Reloading that file then applied the fraction to
                                            // an already-scaled base, so fruit grew by the fraction squared, then the
                                            // fourth power, and so on with each save/load cycle.
                                            float base_fruit_scale;
                                            if (i < fbud_data.flower_base_scales.size() && fbud_data.flower_base_scales.at(i) >= 0) {
                                                base_fruit_scale = fbud_data.flower_base_scales.at(i);
                                            } else {
                                                base_fruit_scale = phytomer_ptr->phytomer_parameters.inflorescence.fruit_prototype_scale.val();
                                            }

                                            // Create fruit geometry with computed base, saved rotations, and recalculated peduncle axis
                                            phytomer_ptr->createInflorescenceGeometry(fbud, fruit_base_computed, recalculated_peduncle_axis, saved_pitch, saved_roll, saved_azimuth, saved_yaw, base_fruit_scale, false, fbud_data.flower_rotations.at(i).gravity_fraction);
                                        }

                                        // Now grow every fruit on this bud from its mature size down to the size it
                                        // had when the file was written, the same way the fruit-growth step of
                                        // advanceTime() does. This runs once for the whole bud, not once per fruit:
                                        // setInflorescenceScaleFraction() scales all of the bud's fruit together and
                                        // returns immediately when the bud is already at the requested fraction.
                                        fbud.current_fruit_scale_factor = 1.f;
                                        phytomer_ptr->setInflorescenceScaleFraction(fbud, fbud_data.current_fruit_scale_factor);

                                        // Restore the swing the peduncle had been given out of a branch. The peduncle and fruit above were rebuilt unswung from the bud's base, which is the hinge,
                                        // so the saved world-frame rotation applies as it was; the later updateShootNodes() only translates and carries it along.
                                        if (fbud_data.peduncle_swing_angle_deg > 0.f) {
                                            phytomer_ptr->applyPeduncleSwing(fbud, fbud_data.peduncle_swing_axis, deg2rad(fbud_data.peduncle_swing_angle_deg));
                                        }
                                        // Then each fruit's own tilt, whose saved axis is in the frame of the swung peduncle
                                        for (size_t i = 0; i < fbud.inflorescence_objIDs.size() && i < fbud_data.flower_rotations.size(); i++) {
                                            if (fbud_data.flower_rotations.at(i).contact_tilt_angle > 0.f) {
                                                phytomer_ptr->applyFruitContactTilt(fbud, i, fbud_data.flower_rotations.at(i).contact_tilt_axis, fbud_data.flower_rotations.at(i).contact_tilt_angle);
                                            }
                                        }
                                    }
                                }

                                // A peduncle held as placed, and flowers or fruit placed from measurements, are put back as they were recorded. The plant's reconstructed stem need not put the bud
                                // exactly where it was when the file was written, so the recorded geometry is moved with the bud.
                                FloralBud &restored_fbud = phytomer_ptr->floral_buds.at(petiole).at(bud);
                                if (fbud_data.peduncle_placement != FloralPlacement::GROWN || fbud_data.prescribed_flower_count > 0) {
                                    if (!phytomer_ptr->peduncleHasJoint(uint(petiole), uint(bud))) {
                                        helios_runtime_error("ERROR (PlantArchitecture::readPlantStructureXML): A floral bud recorded with a placed peduncle or a prescribed number of flowers has no peduncle once rebuilt. The shoot type's "
                                                             "flower or fruit prototype may be missing.");
                                    }
                                }
                                vec3 placement_shift = nullorigin;
                                if (fbud_data.peduncle_placement != FloralPlacement::GROWN) {
                                    placement_shift = restored_fbud.base_position - fbud_data.placed_peduncle_nodes.front();
                                    std::vector<vec3> placed_nodes = fbud_data.placed_peduncle_nodes;
                                    for (vec3 &node: placed_nodes) {
                                        node = node + placement_shift;
                                    }
                                    phytomer_ptr->replacePeduncleCenterline(restored_fbud, placed_nodes, fbud_data.placed_peduncle_radii);
                                    restored_fbud.peduncle_placement = fbud_data.peduncle_placement;
                                }
                                restored_fbud.prescribed_flower_count = fbud_data.prescribed_flower_count;
                                for (size_t i = 0; i < fbud_data.flower_prescribed.size(); i++) {
                                    if (!fbud_data.flower_prescribed.at(i)) {
                                        continue;
                                    }
                                    if (i >= restored_fbud.inflorescence_objIDs.size()) {
                                        helios_runtime_error("ERROR (PlantArchitecture::readPlantStructureXML): A prescribed flower or fruit was recorded for a floral bud that was rebuilt with fewer flowers or fruit.");
                                    }
                                    phytomer_ptr->moveFloralOrganToFrame(restored_fbud, i, fbud_data.prescribed_flower_bases.at(i) + placement_shift, fbud_data.prescribed_flower_axes.at(i), fbud_data.prescribed_flower_normals.at(i), 1.f);
                                    AxisRotation &organ_rotation = restored_fbud.inflorescence_rotation.at(i);
                                    organ_rotation.organ_placement = FloralPlacement::PRESCRIBED;
                                    organ_rotation.gravity_fraction = 0;
                                    organ_rotation.peduncle_axis = polylineTangentAtClosestPoint(phytomer_ptr->peduncle_vertices.at(petiole).at(bud), restored_fbud.inflorescence_bases.at(i));
                                }
                                restored_fbud.flower_sizes_prescribed = fbud_data.flower_sizes_prescribed;
                            } else {
                                // For states that don't create geometry (DORMANT, DEAD, ACTIVE), just set the state
                                fbud.state = desired_state;
                            }
                        }
                    }
                }

                phytomer_count++;
            } // phytomers

        } // shoots

        // Push the reconstructed internode geometry into the Context. The shoots and phytomers above were
        // created through the normal growth API, so each internode Tube currently holds the geometry that the
        // Phytomer constructor built from the library parameters, not the geometry reconstructed from the XML.
        // Without this sync a restored plant renders the wrong shape until the first advanceTime(). This is
        // only safe because the reconstruction now honors the vertex-sharing convention, so the flattened node
        // count matches the Tube. updateShootNodes() recurses through childIDs, so one call on the base shoot
        // covers the whole shoot tree.
        if (!plant_instances.at(plantID).shoot_tree.empty()) {
            plant_instances.at(plantID).shoot_tree.front()->updateShootNodes(true);
        }

        // Restore where the plant was in its season: the season clock, the dormancy of each shoot and phytomer, and the state and
        // clocks of each bud. Done last, over the finished shoot tree, because rebuilding the plant above goes through the growth
        // calls that construct every shoot dormant with the clock at zero. All of the tags are optional: a file written before
        // they existed has none, and its plant comes back dormant as it always did.
        {
            const std::string caller = "PlantArchitecture::readPlantStructureXML";
            if (pugi::xml_node node = plant.child("time_since_dormancy")) {
                plant_instances.at(plantID).time_since_dormancy = parse_xml_tag_float(node, "time_since_dormancy", caller);
            }

            // Collect the <floral_bud> tags of a phytomer, wherever they sit beneath it (they are written under their petiole,
            // or apart from it when the petiole's leaf has been shed)
            std::function<void(const pugi::xml_node &, std::vector<pugi::xml_node> &)> collectFloralBuds = [&collectFloralBuds](const pugi::xml_node &parent, std::vector<pugi::xml_node> &found) {
                for (pugi::xml_node child = parent.first_child(); child; child = child.next_sibling()) {
                    if (std::string(child.name()) == "floral_bud") {
                        found.push_back(child);
                    } else {
                        collectFloralBuds(child, found);
                    }
                }
            };

            // Whether every node has the leaf area it supports, and every node its buds' shoots, which files written before those tags existed do not
            bool supported_leaf_area_saved = true;
            bool bud_shoots_saved = true;

            for (pugi::xml_node shoot = plant.child("shoot"); shoot; shoot = shoot.next_sibling("shoot")) {
                const int shootID_in_file = shoot.attribute("ID").as_int();
                auto mapped = shoot_ID_mapping.find(shootID_in_file);
                if (mapped == shoot_ID_mapping.end()) {
                    continue;
                }
                auto &restored_shoot = plant_instances.at(plantID).shoot_tree.at(mapped->second);

                if (pugi::xml_node node = shoot.child("is_dormant")) {
                    restored_shoot->isdormant = parse_xml_tag_int(node, "is_dormant", caller) != 0;
                }
                if (pugi::xml_node node = shoot.child("dormancy_cycles")) {
                    restored_shoot->dormancy_cycles = uint(parse_xml_tag_int(node, "dormancy_cycles", caller));
                }
                // Set whether or not the tag is present: replaying the shoot's construction may have woken its floral buds, and a dormant shoot left marked awake would never have them woken at its next
                // dormancy break.
                restored_shoot->floral_buds_awake = false;
                restored_shoot->budbreak_delay = 0.f;
                if (pugi::xml_node node = shoot.child("floral_buds_awake")) {
                    restored_shoot->floral_buds_awake = parse_xml_tag_int(node, "floral_buds_awake", caller) != 0;
                }
                if (pugi::xml_node node = shoot.child("budbreak_delay")) {
                    restored_shoot->budbreak_delay = parse_xml_tag_float(node, "budbreak_delay", caller);
                }
                if (pugi::xml_node node = shoot.child("meristem_is_alive")) {
                    restored_shoot->meristem_is_alive = parse_xml_tag_int(node, "meristem_is_alive", caller) != 0;
                }
                if (pugi::xml_node node = shoot.child("phyllochron_counter")) {
                    restored_shoot->phyllochron_counter = parse_xml_tag_float(node, "phyllochron_counter", caller);
                }
                if (pugi::xml_node node = shoot.child("nodes_this_season")) {
                    restored_shoot->nodes_this_season = uint(parse_xml_tag_int(node, "nodes_this_season", caller));
                }

                size_t phytomer_index = 0;
                for (pugi::xml_node phytomer = shoot.child("phytomer"); phytomer; phytomer = phytomer.next_sibling("phytomer"), phytomer_index++) {
                    if (phytomer_index >= restored_shoot->phytomers.size()) {
                        break;
                    }
                    auto &restored_phytomer = restored_shoot->phytomers.at(phytomer_index);

                    if (pugi::xml_node node = phytomer.child("phytomer_is_dormant")) {
                        restored_phytomer->isdormant = parse_xml_tag_int(node, "phytomer_is_dormant", caller) != 0;
                    }

                    // Rebuilding the plant added up the area of its leaves as they were first built, which is not the size they have been given since
                    if (pugi::xml_node node = phytomer.child("downstream_leaf_area")) {
                        restored_phytomer->downstream_leaf_area = parse_xml_tag_float(node, "downstream_leaf_area", caller);
                    } else {
                        supported_leaf_area_saved = false;
                    }

                    if (pugi::xml_node node = phytomer.child("vegetative_bud_states")) {
                        // Petiole by petiole, each petiole's buds followed by a semicolon
                        const std::vector<std::string> petiole_lists = separate_string_by_delimiter(node.child_value(), ";");
                        for (size_t petiole = 0; petiole < restored_phytomer->axillary_vegetative_buds.size() && petiole < petiole_lists.size(); petiole++) {
                            std::istringstream state_stream(petiole_lists.at(petiole));
                            auto &petiole_buds = restored_phytomer->axillary_vegetative_buds.at(petiole);
                            int state_value;
                            for (size_t bud = 0; bud < petiole_buds.size() && (state_stream >> state_value); bud++) {
                                if (state_value < int(BUD_DORMANT) || state_value > int(BUD_DEAD)) {
                                    helios_runtime_error("ERROR (" + caller + "): Shoot " + std::to_string(shootID_in_file) + " in '" + filename + "' has a vegetative bud state of " + std::to_string(state_value) +
                                                         " in tag <vegetative_bud_states>, which is not a valid bud state.");
                                }
                                petiole_buds.at(bud).state = static_cast<BudState>(state_value);
                            }
                        }
                    }

                    // The buds' clocks. A file written before these tags existed did not record them; its buds take the age of their node, which is what bud break was timed from then.
                    for (auto &petiole_buds: restored_phytomer->axillary_vegetative_buds) {
                        for (auto &vbud: petiole_buds) {
                            vbud.time_counter = restored_phytomer->age;
                            vbud.break_time_drawn = false;
                        }
                    }
                    auto readVegetativeBudValues = [&](const char *tag, const std::function<void(VegetativeBud &, float)> &apply) {
                        pugi::xml_node node = phytomer.child(tag);
                        if (!node) {
                            return;
                        }
                        const std::vector<std::string> petiole_lists = separate_string_by_delimiter(node.child_value(), ";");
                        for (size_t petiole = 0; petiole < restored_phytomer->axillary_vegetative_buds.size() && petiole < petiole_lists.size(); petiole++) {
                            std::istringstream value_stream(petiole_lists.at(petiole));
                            auto &petiole_buds = restored_phytomer->axillary_vegetative_buds.at(petiole);
                            float value;
                            for (size_t bud = 0; bud < petiole_buds.size() && (value_stream >> value); bud++) {
                                apply(petiole_buds.at(bud), value);
                            }
                        }
                    };
                    readVegetativeBudValues("vegetative_bud_time_counters", [](VegetativeBud &vbud, float value) { vbud.time_counter = value; });
                    readVegetativeBudValues("vegetative_bud_break_times", [](VegetativeBud &vbud, float value) {
                        vbud.break_time_drawn = value >= 0.f;
                        vbud.break_time = std::max(0.f, value);
                    });

                    // The shoot each bud has grown, and the type of shoot it grows or was considered for
                    if (phytomer.child("vegetative_bud_shoot_IDs")) {
                        readVegetativeBudValues("vegetative_bud_shoot_IDs", [&](VegetativeBud &vbud, float value) {
                            const int bud_shootID_in_file = int(value);
                            if (bud_shootID_in_file == -1) {
                                vbud.shoot_ID = uint(-1);
                            } else if (bud_shootID_in_file == -2) {
                                vbud.shoot_ID = VegetativeBud::pruned_shoot_ID;
                            } else {
                                const auto bud_shoot = shoot_ID_mapping.find(bud_shootID_in_file);
                                if (bud_shoot == shoot_ID_mapping.end()) {
                                    helios_runtime_error("ERROR (" + caller + "): A vegetative bud of shoot " + std::to_string(shootID_in_file) + " in '" + filename + "' is said in tag <vegetative_bud_shoot_IDs> to have grown shoot " +
                                                         std::to_string(bud_shootID_in_file) + ", but the file has no such shoot.");
                                }
                                vbud.shoot_ID = uint(bud_shoot->second);
                            }
                        });
                        pugi::xml_node type_node = phytomer.child("vegetative_bud_shoot_type");
                        for (auto &petiole_buds: restored_phytomer->axillary_vegetative_buds) {
                            for (auto &vbud: petiole_buds) {
                                if (type_node) {
                                    vbud.shoot_type_label = type_node.child_value();
                                    type_node = type_node.next_sibling("vegetative_bud_shoot_type");
                                }
                            }
                        }
                    } else {
                        bud_shoots_saved = false;
                    }

                    std::vector<pugi::xml_node> floral_bud_nodes;
                    collectFloralBuds(phytomer, floral_bud_nodes);
                    for (const pugi::xml_node &floral_bud: floral_bud_nodes) {
                        if (!floral_bud.child("bud_time_counter") || !floral_bud.child("parent_index") || !floral_bud.child("bud_index")) {
                            continue;
                        }
                        const bool is_terminal = floral_bud.child("is_terminal") && parse_xml_tag_int(floral_bud.child("is_terminal"), "is_terminal", caller) != 0;
                        const int bud_index = parse_xml_tag_int(floral_bud.child("bud_index"), "bud_index", caller);
                        const int parent_index = parse_xml_tag_int(floral_bud.child("parent_index"), "parent_index", caller);
                        // An axillary bud is filed under its petiole. A terminal bud records the phytomer it came from in the
                        // same field, so it is found by its bud index among the terminal buds instead.
                        for (auto &petiole_buds: restored_phytomer->floral_buds) {
                            for (auto &fbud: petiole_buds) {
                                const bool same_petiole = is_terminal || int(fbud.parent_index) == parent_index;
                                if (fbud.isterminal == is_terminal && int(fbud.bud_index) == bud_index && same_petiole) {
                                    fbud.time_counter = parse_xml_tag_float(floral_bud.child("bud_time_counter"), "bud_time_counter", caller);
                                    if (pugi::xml_node node = floral_bud.child("bud_age")) {
                                        fbud.age = parse_xml_tag_float(node, "bud_age", caller);
                                    }
                                    if (pugi::xml_node node = floral_bud.child("previous_fruit_scale_factor")) {
                                        fbud.previous_fruit_scale_factor = parse_xml_tag_float(node, "previous_fruit_scale_factor", caller);
                                    }
                                    // Absent tags are delays of 0, which is what the writer omits; set either way, since rebuilding the bud may have drawn one
                                    fbud.flowering_delay = 0.f;
                                    fbud.fruit_maturity_delay = 0.f;
                                    if (pugi::xml_node node = floral_bud.child("bud_flowering_delay")) {
                                        fbud.flowering_delay = parse_xml_tag_float(node, "bud_flowering_delay", caller);
                                    }
                                    if (pugi::xml_node node = floral_bud.child("bud_fruit_maturity_delay")) {
                                        fbud.fruit_maturity_delay = parse_xml_tag_float(node, "bud_fruit_maturity_delay", caller);
                                    }
                                    // A fruiting bud is restored to its state directly rather than through fruit set, where it takes this period from its phytomer, so it comes from the file. A file
                                    // written before the tag existed keeps whatever rebuilding the bud gave it.
                                    if (pugi::xml_node node = floral_bud.child("bud_inflorescence_maturity_period")) {
                                        fbud.dd_to_inflorescence_maturity = parse_xml_tag_float(node, "bud_inflorescence_maturity_period", caller);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            auto &restored_shoot_tree = plant_instances.at(plantID).shoot_tree;
            if (!supported_leaf_area_saved) {
                // An older file. The leaves it holds are added up instead. That is somewhat less than the plant had counted, since the leaves it has shed are not in the file and juvenile leaves were counted
                // at the size of mature ones, so its stems thicken again only once it has made up the difference.
                for (const auto &restored_shoot: restored_shoot_tree) {
                    for (const auto &restored_phytomer: restored_shoot->phytomers) {
                        restored_phytomer->downstream_leaf_area = 0.f;
                    }
                }
                for (const auto &restored_shoot: restored_shoot_tree) {
                    for (size_t node = 0; node < restored_shoot->phytomers.size(); node++) {
                        restored_shoot->propagateDownstreamLeafArea(restored_shoot.get(), uint(node), restored_shoot->phytomers.at(node)->getLeafArea());
                    }
                }
            }
            if (!bud_shoots_saved) {
                // An older file. Each lateral is taken to have grown from the first spent bud at the place it is attached to.
                for (const auto &restored_shoot: restored_shoot_tree) {
                    if (restored_shoot->parent_shoot_ID < 0 || restored_shoot->is_axis_continuation) {
                        continue;
                    }
                    auto &parent_buds = restored_shoot_tree.at(restored_shoot->parent_shoot_ID)->phytomers.at(restored_shoot->parent_node_index)->axillary_vegetative_buds;
                    if (restored_shoot->parent_petiole_index >= parent_buds.size()) {
                        continue;
                    }
                    for (VegetativeBud &vbud: parent_buds.at(restored_shoot->parent_petiole_index)) {
                        if (vbud.state == BUD_DEAD && vbud.shoot_ID == uint(-1)) {
                            vbud.shoot_ID = uint(restored_shoot->ID);
                            vbud.shoot_type_label = restored_shoot->shoot_type_label;
                            break;
                        }
                    }
                }
            }
        }

    } // plant instances

    if (!quiet) {
        std::cout << "done." << std::endl;
    }

    // The leaves were rebuilt with the first image of their series after their phytomers had recorded a stage, and the ages that select the current one have been restored by now
    for (uint plantID: plantIDs) {
        updatePlantLeafTextureStages(plantID, true);
        assignDefaultOrganSpectra(plantID);
    }

    return plantIDs;
}

// ---- USD Articulated Rigid Body Export for IsaacSim ---- //

namespace {

enum USDLinkType { USD_LINK_CAPSULE, USD_LINK_MESH };

struct USDMaterial {
    std::string name;          // Unique material name for USD prim
    std::string texture_file;  // Absolute path to texture image (empty if color-only)
    RGBcolor color;            // Diffuse color (used when no texture, or as fallback)
    // Decoded normals of the Context material's normal or bump map (strength, green flip and bump conversion applied), written as a tangent-space normal map; null if none
    std::shared_ptr<const NormalMapTexels> normal_map;
};

struct USDLink {
    std::string name;
    vec3 position;          // World-space center of mass (the midpoint of a capsule)
    float qw, qx, qy, qz;  // Orientation quaternion (rotation from Z-axis to segment axis)
    float radius;
    float half_length;       // Half-length of cylinder shaft
    float mass;
    vec3 inertia_diagonal;   // (Ixx, Iyy, Izz)
    int parent_link_index;   // -1 for root
    USDLinkType link_type = USD_LINK_CAPSULE;
    int material_index = -1; // Index into ArticulationData::materials (-1 = default physics material)
    PlantArticulationLinkType organ_type = ARTICULATION_LINK_INTERNODE;
    PlantJointID joint;      // Innermost joint of the plant skeleton that carries the link
    uint source_objID = 0;   // Context object the link was built from (0 = none)

    // Mesh data (only used when link_type == USD_LINK_MESH)
    std::vector<vec3> mesh_vertices;   // In local space (center of mass at origin)
    std::vector<vec2> mesh_uvs;        // Per-vertex UV coordinates
    std::vector<int> mesh_face_vertex_counts;
    std::vector<int> mesh_face_vertex_indices;

    // Which segment of a divided leaf the link is, and the vertices of the leaf object that move with it
    uint leaf_segment = 0;
    uint leaf_segment_count = 1;
    std::vector<uint> segment_vertices;
};

struct USDJoint {
    std::string name;
    int parent_link_index;
    int child_link_index;
    vec3 local_pos_parent;   // Joint anchor in parent local frame
    vec3 local_pos_child;    // Joint anchor in child local frame
    float stiffness;         // N*m/rad
    float damping;           // N*m*s/rad
    float armature = 0;      // kg*m^2, artificial inertia added at the joint
    bool is_fixed;           // true for world anchor joint
    // Orientation of joint frame in child body's local space.
    // Encodes relative rotation so that zero joint angle reproduces the rest pose.
    // localRot0 is always identity; localRot1 = inverse(child_quat) * parent_quat.
    float local_rot1_w = 1, local_rot1_x = 0, local_rot1_y = 0, local_rot1_z = 0;
    bool is_hinge = false;   // Turns only about the y-axis of the child link, which lies across the leaf blade
    vec3 spring_preload;     // N*m in the child link frame, exerted by the spring on the child in the rest pose
};

float computeCapsuleVolume(float radius, float half_length) {
    float cylinder_vol = M_PI * radius * radius * 2.f * half_length;
    float sphere_vol = (4.f / 3.f) * M_PI * radius * radius * radius;
    return cylinder_vol + sphere_vol;
}

vec3 computeCapsuleInertia(float mass, float radius, float half_length) {
    float L = 2.f * half_length;
    float Ixx = mass * (3.f * radius * radius + L * L) / 12.f;
    float Iyy = Ixx;
    float Izz = mass * radius * radius / 2.f;
    return {Ixx, Iyy, Izz};
}

vec3 computeSphereInertia(float mass, float radius) {
    float I = 0.4f * mass * radius * radius;
    return {I, I, I};
}

float computeJointStiffness(float E, float radius, float segment_length) {
    float I = M_PI * radius * radius * radius * radius / 4.f;
    return E * I / segment_length;
}

// Stiffness-proportional damping. Sizing the damping from the inertia of the single link below the joint leaves it
// orders of magnitude too small next to the mass the joint actually carries, so oscillations never decay.
float computeJointDamping(float stiffness, float damping_time_constant) {
    return damping_time_constant * stiffness;
}

// Artificial inertia that caps the joint's own natural frequency, sqrt(stiffness/armature), at stability_ratio times
// the physics step rate. Beam stiffness on a short, light segment is otherwise far too stiff for the solver to
// integrate. The armature is small next to the inertia of the limb beyond the joint, so limb-scale motion is unaffected.
float computeJointArmature(float stiffness, float stability_ratio, float physics_steps_per_second) {
    float max_natural_frequency = stability_ratio * physics_steps_per_second;
    return stiffness / (max_natural_frequency * max_natural_frequency);
}

void axisToQuaternion(const vec3 &axis_dir, float &qw, float &qx, float &qy, float &qz) {
    vec3 z_axis(0, 0, 1);
    vec3 a = axis_dir;
    float mag = a.magnitude();
    if (mag < 1e-8f) {
        qw = 1; qx = 0; qy = 0; qz = 0;
        return;
    }
    a = a / mag;

    float dot = z_axis.x * a.x + z_axis.y * a.y + z_axis.z * a.z;

    if (dot > 0.9999f) {
        qw = 1; qx = 0; qy = 0; qz = 0;
        return;
    }
    if (dot < -0.9999f) {
        qw = 0; qx = 1; qy = 0; qz = 0;
        return;
    }

    vec3 cross_prod;
    cross_prod.x = z_axis.y * a.z - z_axis.z * a.y;
    cross_prod.y = z_axis.z * a.x - z_axis.x * a.z;
    cross_prod.z = z_axis.x * a.y - z_axis.y * a.x;

    qw = 1.f + dot;
    qx = cross_prod.x;
    qy = cross_prod.y;
    qz = cross_prod.z;

    float norm = std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
    qw /= norm;
    qx /= norm;
    qy /= norm;
    qz /= norm;
}

// Quaternion multiplication: result = a * b (Hamilton product)
void quatMultiply(float aw, float ax, float ay, float az,
                  float bw, float bx, float by, float bz,
                  float &rw, float &rx, float &ry, float &rz) {
    rw = aw * bw - ax * bx - ay * by - az * bz;
    rx = aw * bx + ax * bw + ay * bz - az * by;
    ry = aw * by - ax * bz + ay * bw + az * bx;
    rz = aw * bz + ax * by - ay * bx + az * bw;
}

// Compute localRot1 for a joint connecting parent_link to child_link.
// localRot1 = inverse(child_quat) * parent_quat
// This ensures zero joint angle reproduces the rest pose where both bodies
// are at their authored world orientations.
void computeJointLocalRot1(const USDLink &parent, const USDLink &child, USDJoint &joint) {
    // conjugate of child quaternion = inverse for unit quaternions
    float inv_cw = child.qw, inv_cx = -child.qx, inv_cy = -child.qy, inv_cz = -child.qz;
    quatMultiply(inv_cw, inv_cx, inv_cy, inv_cz,
                 parent.qw, parent.qx, parent.qy, parent.qz,
                 joint.local_rot1_w, joint.local_rot1_x, joint.local_rot1_y, joint.local_rot1_z);
}

// Rotate a vector by a unit quaternion: q * v * conjugate(q)
vec3 rotateByQuaternion(float qw, float qx, float qy, float qz, const vec3 &v) {
    float tw, tx, ty, tz, rw, rx, ry, rz;
    quatMultiply(qw, qx, qy, qz, 0.f, v.x, v.y, v.z, tw, tx, ty, tz);
    quatMultiply(tw, tx, ty, tz, qw, -qx, -qy, -qz, rw, rx, ry, rz);
    return {rx, ry, rz};
}

// Compute localPos1 so that the child's end of the joint is at the same point in the rest pose as the parent's end
// (local_pos_parent). PhysX enforces both ends, so if they differ it moves the child when the simulation starts.
void computeJointLocalPosChild(const USDLink &parent, const USDLink &child, USDJoint &joint) {
    vec3 anchor_world = parent.position + rotateByQuaternion(parent.qw, parent.qx, parent.qy, parent.qz, joint.local_pos_parent);
    joint.local_pos_child = rotateByQuaternion(child.qw, -child.qx, -child.qy, -child.qz, anchor_world - child.position);
}

// Link built from one segment of a petiole or peduncle, with the end points of the segment
struct OrganSegmentLink {
    int link_index;
    vec3 start;
    vec3 end;
};

// Find the link that an organ growing at the point attachment hangs from: the leaflets of a compound leaf and the flowers and fruit of a truss grow at points along the petiole or peduncle, not all at its tip.
// Returns fallback_link if the petiole or peduncle has no links, which is the case when all its segments are too short.
int findNearestSegmentLink(const std::vector<OrganSegmentLink> &segment_links, const vec3 &attachment, int fallback_link) {
    int nearest_link = fallback_link;
    float nearest_distance = std::numeric_limits<float>::max();
    for (const OrganSegmentLink &segment: segment_links) {
        const vec3 axis = segment.end - segment.start;
        const float along = clamp((attachment - segment.start) * axis / (axis * axis), 0.f, 1.f);
        const float distance = (attachment - (segment.start + along * axis)).magnitude();
        // An organ where two segments meet hangs from the outer one
        if (distance <= nearest_distance) {
            nearest_distance = distance;
            nearest_link = segment.link_index;
        }
    }
    return nearest_link;
}

struct ArticulationData {
    std::vector<USDLink> links;
    std::vector<USDJoint> joints;
    std::vector<USDMaterial> materials;
    std::map<std::string, int> material_cache; // key -> material index
    uint undivided_leaf_count = 0; // leaves that were to be divided into segments but could not be
};

} // anonymous namespace (temporarily close to define GrowthFrameSnapshot)

// GrowthFrameSnapshot: wraps ArticulationData for growth animation frame storage.
// Defined outside the anonymous namespace so shared_ptr<GrowthFrameSnapshot> in the header works.
struct GrowthFrameSnapshot {
    float time;  // plant age in days at this frame
    ArticulationData artic_data;
};

namespace {

// Look up or create a material entry for the given texture/color combination.
int getOrCreateMaterial(ArticulationData &data, const std::string &texture_file, const RGBcolor &color, std::shared_ptr<const NormalMapTexels> normal_map = nullptr) {
    std::string key = texture_file + "|" + std::to_string(color.r) + "," + std::to_string(color.g) + "," + std::to_string(color.b);
    if (normal_map) {
        key += "|" + normal_map->file + "|" + std::to_string(int(normal_map->kind)) + "|" + std::to_string(normal_map->strength) + "|" + std::to_string(normal_map->flip_green);
    }
    auto it = data.material_cache.find(key);
    if (it != data.material_cache.end()) {
        return it->second;
    }
    int idx = static_cast<int>(data.materials.size());
    USDMaterial mat;
    mat.name = "Material_" + std::to_string(idx);
    mat.texture_file = texture_file;
    mat.color = color;
    mat.normal_map = std::move(normal_map);
    data.materials.push_back(mat);
    data.material_cache[key] = idx;
    return idx;
}

// Get or create a material from a context object by looking up the texture and color
// of its first primitive. Returns the material index.
int getMaterialFromContextObject(Context *context_ptr, uint objID, ArticulationData &data) {
    if (!context_ptr->doesObjectExist(objID)) {
        return -1;
    }
    std::vector<uint> UUIDs = context_ptr->getObjectPrimitiveUUIDs(objID);
    if (UUIDs.empty()) {
        return -1;
    }
    std::string texture_file = context_ptr->getPrimitiveColorTextureFile(UUIDs[0]);
    RGBcolor color = context_ptr->getPrimitiveColor(UUIDs[0]);
    return getOrCreateMaterial(data, texture_file, color, context_ptr->getMaterialNormalMapTexels(context_ptr->getPrimitiveMaterialID(UUIDs[0])));
}

// Apply inverse quaternion rotation to transform a world-space point into the Xform's local frame.
// The Xform has translate + orient, so local = inverseRotate(world - translate).
// Uses the vector rotation formula: v' = v + 2*w*(u x v) + 2*(u x (u x v))
// where q = (w, u) and we use the conjugate q* = (w, -u) for inverse rotation.
vec3 worldToLocal(const vec3 &world_point, const vec3 &xform_position, float qw, float qx, float qy, float qz) {
    vec3 v = world_point - xform_position;
    // Conjugate quaternion for inverse rotation: (qw, -qx, -qy, -qz)
    vec3 u(-qx, -qy, -qz);
    vec3 uv;
    uv.x = u.y * v.z - u.z * v.y;
    uv.y = u.z * v.x - u.x * v.z;
    uv.z = u.x * v.y - u.y * v.x;
    vec3 uuv;
    uuv.x = u.y * uv.z - u.z * uv.y;
    uuv.y = u.z * uv.x - u.x * uv.z;
    uuv.z = u.x * uv.y - u.y * uv.x;
    vec3 result;
    result.x = v.x + 2.f * (qw * uv.x + uuv.x);
    result.y = v.y + 2.f * (qw * uv.y + uuv.y);
    result.z = v.z + 2.f * (qw * uv.z + uuv.z);
    return result;
}

// Build a visual mesh for a tube segment by extracting the primitives belonging to
// that segment from the tube compound object. For a tube with N nodes and R radial
// subdivisions, segment i (between node i and node i+1) has 2*R triangles.
// The UUIDs are ordered: outer loop j=0..R-1, inner loop i=0..N-2, 2 triangles per (j,i).
void buildTubeSegmentVisualMesh(Context *context_ptr, uint tube_objID, int segment_index,
                                int total_segments, ArticulationData &data, USDLink &link) {

    if (!context_ptr->doesObjectExist(tube_objID)) {
        return;
    }

    uint radial_subdivs = context_ptr->getTubeObjectSubdivisionCount(tube_objID);
    std::vector<uint> all_UUIDs = context_ptr->getObjectPrimitiveUUIDs(tube_objID);

    // Collect UUIDs for this segment: for each radial strip j, grab 2 triangles at position (j, segment_index)
    std::vector<uint> seg_UUIDs;
    seg_UUIDs.reserve(2 * radial_subdivs);
    for (uint j = 0; j < radial_subdivs; j++) {
        int base = static_cast<int>(j) * 2 * total_segments + 2 * segment_index;
        if (base + 1 < static_cast<int>(all_UUIDs.size())) {
            seg_UUIDs.push_back(all_UUIDs[base]);
            seg_UUIDs.push_back(all_UUIDs[base + 1]);
        }
    }

    if (seg_UUIDs.empty()) {
        return;
    }

    // Extract mesh data from these primitives
    std::vector<vec3> world_vertices;
    std::vector<vec2> all_uvs;
    std::string texture_file;
    RGBcolor color = make_RGBcolor(0.5f, 0.5f, 0.5f);
    std::shared_ptr<const NormalMapTexels> normal_map;

    for (uint UUID : seg_UUIDs) {
        std::vector<vec3> prim_verts = context_ptr->getPrimitiveVertices(UUID);
        std::vector<vec2> prim_uvs = context_ptr->getPrimitiveTextureUV(UUID);
        if (prim_uvs.empty() && context_ptr->getPrimitiveType(UUID) == PRIMITIVE_TYPE_PATCH) {
            // A patch without its own (u,v) coordinates spans the whole texture (and normal map), corner by corner
            prim_uvs = {make_vec2(0, 0), make_vec2(1, 0), make_vec2(1, 1), make_vec2(0, 1)};
        }
        int base_idx = static_cast<int>(world_vertices.size());
        link.mesh_face_vertex_counts.push_back(static_cast<int>(prim_verts.size()));
        for (int i = 0; i < static_cast<int>(prim_verts.size()); i++) {
            link.mesh_face_vertex_indices.push_back(base_idx + i);
            world_vertices.push_back(prim_verts[i]);
            if (i < static_cast<int>(prim_uvs.size())) {
                all_uvs.push_back(prim_uvs[i]);
            } else {
                all_uvs.push_back(make_vec2(0, 0));
            }
        }

        if (texture_file.empty()) {
            texture_file = context_ptr->getPrimitiveColorTextureFile(UUID);
            color = context_ptr->getPrimitiveColor(UUID);
            normal_map = context_ptr->getMaterialNormalMapTexels(context_ptr->getPrimitiveMaterialID(UUID));
        }
    }

    // Convert to local space: translate to origin then apply inverse rotation
    link.mesh_vertices.resize(world_vertices.size());
    for (size_t i = 0; i < world_vertices.size(); i++) {
        link.mesh_vertices[i] = worldToLocal(world_vertices[i], link.position, link.qw, link.qx, link.qy, link.qz);
    }
    link.mesh_uvs = all_uvs;

    // Assign material
    link.material_index = getOrCreateMaterial(data, texture_file, color, normal_map);
}

// Mean of the square of each coordinate over a triangle: (a^2 + b^2 + c^2 + (a + b + c)^2) / 12
vec3 meanSquareOverTriangle(const vec3 &a, const vec3 &b, const vec3 &c) {
    const vec3 sum = a + b + c;
    return make_vec3(a.x * a.x + b.x * b.x + c.x * c.x + sum.x * sum.x, a.y * a.y + b.y * b.y + c.y * c.y + sum.y * sum.y, a.z * a.z + b.z * b.z + c.z * c.z + sum.z * sum.z) / 12.f;
}

// Moments of inertia about the coordinate axes of a unit mass whose coordinates have the given mean squares
vec3 unitInertia(const vec3 &mean_square) {
    return make_vec3(mean_square.y + mean_square.z, mean_square.x + mean_square.z, mean_square.x + mean_square.y);
}

// Build mesh data from a Helios context object. Vertices are stored in local space, with the center of mass at the
// origin and unrotated axes. Returns the center of mass in world coordinates, and the moments of inertia about it of a
// unit mass in unit_inertia. The mass is spread evenly over the surface, except for a leaflet's stalk, which leaf mass
// per area does not count, or with is_solid over the volume that the mesh encloses. A mesh that does not enclose one,
// such as a flat pod, is treated as a surface. Also extracts UV coordinates and determines the material.
vec3 buildMeshFromContextObject(Context *context_ptr, uint objID, ArticulationData &data, USDLink &link, bool is_solid, vec3 &unit_inertia) {

    std::vector<uint> UUIDs = context_ptr->getObjectPrimitiveUUIDs(objID);

    // Collect all vertices, UVs, and faces
    std::vector<vec3> world_vertices;
    std::vector<vec2> all_uvs;
    std::string texture_file;
    RGBcolor color = make_RGBcolor(0.5f, 0.5f, 0.5f);
    std::shared_ptr<const NormalMapTexels> normal_map;

    struct Facet {
        vec3 a, b, c;
        float area;
    };
    std::vector<Facet> facets;

    for (uint UUID : UUIDs) {
        std::vector<vec3> prim_verts = context_ptr->getPrimitiveVertices(UUID);

        bool is_stalk = false;
        if (context_ptr->doesPrimitiveDataExist(UUID, "object_label")) {
            std::string label;
            context_ptr->getPrimitiveData(UUID, "object_label", label);
            is_stalk = label == "petiolule";
        }
        if (!is_stalk && prim_verts.size() > 2) {
            // The primitive's area leaves out the transparent parts of its texture. Its triangles share it equally: a primitive is a triangle or a rectangle.
            const float area = context_ptr->getPrimitiveArea(UUID) / static_cast<float>(prim_verts.size() - 2);
            for (size_t i = 1; i + 1 < prim_verts.size(); i++) {
                if (area > 0.f) {
                    facets.push_back({prim_verts[0], prim_verts[i], prim_verts[i + 1], area});
                }
            }
        }

        std::vector<vec2> prim_uvs = context_ptr->getPrimitiveTextureUV(UUID);
        if (prim_uvs.empty() && context_ptr->getPrimitiveType(UUID) == PRIMITIVE_TYPE_PATCH) {
            // A patch without its own (u,v) coordinates spans the whole texture (and normal map), corner by corner
            prim_uvs = {make_vec2(0, 0), make_vec2(1, 0), make_vec2(1, 1), make_vec2(0, 1)};
        }
        int base_idx = static_cast<int>(world_vertices.size());
        link.mesh_face_vertex_counts.push_back(static_cast<int>(prim_verts.size()));
        for (int i = 0; i < static_cast<int>(prim_verts.size()); i++) {
            link.mesh_face_vertex_indices.push_back(base_idx + i);
            world_vertices.push_back(prim_verts[i]);
            if (i < static_cast<int>(prim_uvs.size())) {
                all_uvs.push_back(prim_uvs[i]);
            } else {
                all_uvs.push_back(make_vec2(0, 0));
            }
        }

        // Get texture and color from first primitive
        if (texture_file.empty()) {
            texture_file = context_ptr->getPrimitiveColorTextureFile(UUID);
            color = context_ptr->getPrimitiveColor(UUID);
            normal_map = context_ptr->getMaterialNormalMapTexels(context_ptr->getPrimitiveMaterialID(UUID));
        }
    }

    // Center of the surface, summed from one of its corners to keep precision far from the origin
    unit_inertia = nullorigin;
    vec3 center = world_vertices.empty() ? nullorigin : world_vertices.front();
    float total_area = 0.f;
    vec3 area_moment = nullorigin;
    for (const Facet &facet: facets) {
        total_area += facet.area;
        area_moment = area_moment + facet.area / 3.f * ((facet.a - center) + (facet.b - center) + (facet.c - center));
    }
    if (total_area > 0.f) {
        center = center + area_moment / total_area;

        // Center of the enclosed volume, from the tetrahedra between the center of the surface and each triangle. The area vectors of a closed surface add up to zero; a calyx or a small hole leaves a little.
        float volume = 0.f;
        vec3 volume_moment = nullorigin;
        vec3 area_vector = nullorigin;
        float outline_area = 0.f;
        if (is_solid) {
            for (const Facet &facet: facets) {
                const vec3 a = facet.a - center, b = facet.b - center, c = facet.c - center;
                const vec3 normal = 0.5f * cross(b - a, c - a);
                const float tetrahedron = a * cross(b, c) / 6.f;
                volume += tetrahedron;
                volume_moment = volume_moment + tetrahedron / 4.f * (a + b + c);
                area_vector = area_vector + normal;
                outline_area += normal.magnitude();
            }
        }
        const float sphere_volume = std::sqrt(outline_area * outline_area * outline_area / (36.f * PI_F)); // of a sphere with as much surface
        const bool encloses_volume = is_solid && area_vector.magnitude() < 0.15f * outline_area && std::abs(volume) > 0.2f * sphere_volume;
        if (encloses_volume) {
            center = center + volume_moment / volume;
        }

        vec3 mean_square = nullorigin;
        for (const Facet &facet: facets) {
            const vec3 a = facet.a - center, b = facet.b - center, c = facet.c - center;
            if (encloses_volume) {
                // Over a tetrahedron with a corner at the origin, the mean of x^2 is (a^2 + b^2 + c^2 + (a + b + c)^2) / 20
                const float tetrahedron = a * cross(b, c) / 6.f;
                mean_square = mean_square + tetrahedron / volume * 0.6f * meanSquareOverTriangle(a, b, c);
            } else {
                mean_square = mean_square + facet.area / total_area * meanSquareOverTriangle(a, b, c);
            }
        }
        unit_inertia = unitInertia(mean_square);
    }

    // Convert to local space (center of mass at origin)
    link.mesh_vertices.resize(world_vertices.size());
    for (size_t i = 0; i < world_vertices.size(); i++) {
        link.mesh_vertices[i] = world_vertices[i] - center;
    }
    link.mesh_uvs = all_uvs;

    // Assign material
    link.material_index = getOrCreateMaterial(data, texture_file, color, normal_map);

    return center;
}

std::string sanitizePrimName(const std::string &name) {
    std::string result;
    result.reserve(name.size());
    for (char c : name) {
        if (std::isalnum(c) || c == '_') {
            result += c;
        } else {
            result += '_';
        }
    }
    return result;
}

// Least mass in kg of a link of a leaf. Leaves that have just emerged weigh next to nothing, which physics engines handle poorly; this is the weight of a few square millimeters of leaf, too little to matter to the plant.
constexpr float minimum_leaf_link_mass = 1e-6f;

// Moments of inertia of a leaf link, kept to at least that of the least mass 0.1 mm away. MuJoCo refuses moving bodies with next to none.
vec3 boundLeafInertia(const vec3 &inertia) {
    constexpr float minimum = minimum_leaf_link_mass * 1e-4f * 1e-4f;
    return make_vec3(std::max(inertia.x, minimum), std::max(inertia.y, minimum), std::max(inertia.z, minimum));
}

// ---- Leaves that bend ---- //

// Piece of a leaf blade between two cuts across it, in world coordinates
struct LeafBladeSegment {
    std::vector<vec3> vertices; // corners of each triangle in turn
    std::vector<vec2> uvs;
    float area = 0; // one-sided, without the transparent parts of the texture
    vec3 centroid;
    float length = 0; // along the blade, between the centers of its two cuts
};

// Leaf blade cut across into segments of equal length along its midrib
struct DividedLeafBlade {
    std::vector<LeafBladeSegment> segments;
    std::vector<vec3> cut_centers; // from the base of the blade to its tip: one more than there are segments
    std::vector<vec3> cut_directions; // unit vectors across the blade at the same places
    std::vector<uint> vertex_segments; // the segment that each vertex of the leaf object moves with
};

// Divide the blade of a leaf built by GenericLeafPrototype(). The texture coordinate u of its vertices runs evenly from the base of the midrib to its tip however the blade is curved or drooped, so a cut follows a line of constant u.
// Returns false if the leaf cannot be divided, because it has no shared vertices or a segment would have no surface.
bool divideLeafBlade(const Context *context_ptr, uint objID, uint segment_count, DividedLeafBlade &blade) {

    if (context_ptr->getObjectType(objID) != OBJECT_TYPE_POLYMESH || context_ptr->getPolymeshObjectFaceCount(objID) == 0) {
        return false;
    }
    const std::vector<vec2> vertex_uv = context_ptr->getPolymeshObjectVertexUV(objID);
    if (vertex_uv.size() != context_ptr->getPolymeshObjectVertexCount(objID)) {
        return false;
    }

    struct Corner {
        vec3 position;
        vec2 uv;
        float station; // distance along the blade in segments, from 0 at its base to segment_count at its tip
    };
    struct Facet {
        std::array<Corner, 3> corners;
        float solid_fraction;
    };
    std::vector<Facet> facets;
    float u_base = std::numeric_limits<float>::max();
    float u_tip = std::numeric_limits<float>::lowest();
    for (uint UUID: context_ptr->getObjectPrimitiveUUIDs(objID)) {
        if (context_ptr->doesPrimitiveDataExist(UUID, "object_label")) {
            std::string label;
            context_ptr->getPrimitiveData(UUID, "object_label", label);
            if (label == "petiolule") {
                continue;
            }
        }
        const std::vector<vec3> positions = context_ptr->getPrimitiveVertices(UUID);
        const std::vector<vec2> uvs = context_ptr->getPrimitiveTextureUV(UUID);
        if (positions.size() != 3 || uvs.size() != 3) {
            return false;
        }
        const float area = 0.5f * cross(positions[1] - positions[0], positions[2] - positions[0]).magnitude();
        if (!(area > 0.f)) {
            continue;
        }
        Facet facet;
        facet.solid_fraction = context_ptr->getPrimitiveArea(UUID) / area;
        for (int c = 0; c < 3; c++) {
            facet.corners[c] = {positions[c], uvs[c], 0.f};
            u_base = std::min(u_base, uvs[c].x);
            u_tip = std::max(u_tip, uvs[c].x);
        }
        facets.push_back(facet);
    }
    if (facets.empty() || !(u_tip > u_base)) {
        return false;
    }

    // Rounding must not leave a sliver between a cut and a row of vertices that lies on it
    constexpr float tolerance = 1e-3f;
    auto stationOf = [&](float u) {
        const float station = clamp((u - u_base) / (u_tip - u_base), 0.f, 1.f) * float(segment_count);
        const float nearest_cut = std::round(station);
        return std::fabs(station - nearest_cut) < tolerance ? nearest_cut : station;
    };

    blade.segments.assign(segment_count, LeafBladeSegment());
    // Sums over the pieces of each cut: its length, its length times its center, and the vector along it toward increasing v
    std::vector<float> cut_length(segment_count + 1, 0.f);
    std::vector<vec3> cut_moment(segment_count + 1, nullorigin);
    std::vector<vec3> cut_vector(segment_count + 1, nullorigin);

    for (Facet &facet: facets) {
        float lowest = float(segment_count);
        float highest = 0.f;
        for (Corner &corner: facet.corners) {
            corner.station = stationOf(corner.uv.x);
            lowest = std::min(lowest, corner.station);
            highest = std::max(highest, corner.station);
        }
        for (uint k = 0; k < segment_count; k++) {
            const float near_cut = float(k);
            const float far_cut = float(k + 1);
            if (!(lowest < far_cut && highest > near_cut)) {
                continue;
            }
            // Part of the facet between the two cuts
            std::vector<Corner> polygon(facet.corners.begin(), facet.corners.end());
            for (int side = 0; side < 2; side++) {
                const float cut = side == 0 ? near_cut : far_cut;
                auto isInside = [&](const Corner &corner) { return side == 0 ? corner.station >= cut : corner.station <= cut; };
                std::vector<Corner> clipped;
                for (size_t c = 0; c < polygon.size(); c++) {
                    const Corner &start = polygon[c];
                    const Corner &end = polygon[(c + 1) % polygon.size()];
                    if (isInside(start)) {
                        clipped.push_back(start);
                    }
                    if (isInside(start) != isInside(end) && start.station != cut && end.station != cut) {
                        const float t = (cut - start.station) / (end.station - start.station);
                        clipped.push_back({start.position + t * (end.position - start.position), start.uv + t * (end.uv - start.uv), cut});
                    }
                }
                polygon = std::move(clipped);
            }

            LeafBladeSegment &segment = blade.segments[k];
            for (size_t c = 1; c + 1 < polygon.size(); c++) {
                const Corner *triangle[3] = {&polygon[0], &polygon[c], &polygon[c + 1]};
                const float area = 0.5f * cross(triangle[1]->position - triangle[0]->position, triangle[2]->position - triangle[0]->position).magnitude();
                if (!(area > 0.f)) {
                    continue;
                }
                vec3 center = nullorigin;
                for (const Corner *corner: triangle) {
                    segment.vertices.push_back(corner->position);
                    segment.uvs.push_back(corner->uv);
                    center = center + corner->position / 3.f;
                }
                segment.area += area * facet.solid_fraction;
                segment.centroid = segment.centroid + area * facet.solid_fraction * center;
            }
            // Edges on the far cut, and for the first segment on the base of the blade, so that each cut is measured once
            for (size_t c = 0; c < polygon.size(); c++) {
                const Corner &start = polygon[c];
                const Corner &end = polygon[(c + 1) % polygon.size()];
                for (const uint cut: {k, k + 1}) {
                    if ((cut == k && k > 0) || start.station != float(cut) || end.station != float(cut)) {
                        continue;
                    }
                    const vec3 along = end.uv.y >= start.uv.y ? end.position - start.position : start.position - end.position;
                    const float length = along.magnitude();
                    cut_length[cut] += length;
                    cut_moment[cut] = cut_moment[cut] + 0.5f * length * (start.position + end.position);
                    cut_vector[cut] = cut_vector[cut] + along;
                }
            }
        }
    }

    blade.cut_centers.resize(segment_count + 1);
    blade.cut_directions.resize(segment_count + 1);
    for (uint cut = 0; cut <= segment_count; cut++) {
        if (!(cut_length[cut] > 0.f) || !(cut_vector[cut].magnitude() > 0.f)) {
            return false;
        }
        blade.cut_centers[cut] = cut_moment[cut] / cut_length[cut];
        blade.cut_directions[cut] = cut_vector[cut] / cut_vector[cut].magnitude();
    }
    for (uint k = 0; k < segment_count; k++) {
        LeafBladeSegment &segment = blade.segments[k];
        segment.length = (blade.cut_centers[k + 1] - blade.cut_centers[k]).magnitude();
        if (!(segment.area > 0.f) || !(segment.length > 0.f)) {
            return false;
        }
        segment.centroid = segment.centroid / segment.area;
    }

    // The stalk of a leaflet has u = 0 throughout, so it moves with the first segment
    blade.vertex_segments.reserve(vertex_uv.size());
    for (const vec2 &uv: vertex_uv) {
        blade.vertex_segments.push_back(std::min(segment_count - 1, uint(stationOf(uv.x))));
    }
    return true;
}

// Give a link the frame of a segment of a leaf blade: x along the blade, y across it, and z out of its upper side, with its origin at the center of mass. The axes are then the principal axes of a flat segment, and its hinge turns about y.
void placeLeafSegment(const DividedLeafBlade &blade, uint k, float mass_per_area, USDLink &link) {
    const LeafBladeSegment &segment = blade.segments.at(k);
    vec3 y_axis = blade.cut_directions.at(k);
    vec3 x_axis = blade.cut_centers.at(k + 1) - blade.cut_centers.at(k);
    vec3 z_axis = cross(x_axis, y_axis);
    z_axis.normalize();
    x_axis = cross(y_axis, z_axis);
    x_axis.normalize();

    // Quaternion of the rotation whose columns are the three axes, from its largest component
    const float trace = x_axis.x + y_axis.y + z_axis.z;
    if (trace > 0.f) {
        const float s = 2.f * std::sqrt(trace + 1.f);
        link.qw = 0.25f * s;
        link.qx = (y_axis.z - z_axis.y) / s;
        link.qy = (z_axis.x - x_axis.z) / s;
        link.qz = (x_axis.y - y_axis.x) / s;
    } else if (x_axis.x > y_axis.y && x_axis.x > z_axis.z) {
        const float s = 2.f * std::sqrt(1.f + x_axis.x - y_axis.y - z_axis.z);
        link.qw = (y_axis.z - z_axis.y) / s;
        link.qx = 0.25f * s;
        link.qy = (y_axis.x + x_axis.y) / s;
        link.qz = (z_axis.x + x_axis.z) / s;
    } else if (y_axis.y > z_axis.z) {
        const float s = 2.f * std::sqrt(1.f + y_axis.y - x_axis.x - z_axis.z);
        link.qw = (z_axis.x - x_axis.z) / s;
        link.qx = (y_axis.x + x_axis.y) / s;
        link.qy = 0.25f * s;
        link.qz = (z_axis.y + y_axis.z) / s;
    } else {
        const float s = 2.f * std::sqrt(1.f + z_axis.z - x_axis.x - y_axis.y);
        link.qw = (x_axis.y - y_axis.x) / s;
        link.qx = (z_axis.x + x_axis.z) / s;
        link.qy = (z_axis.y + y_axis.z) / s;
        link.qz = 0.25f * s;
    }
    link.position = segment.centroid;
    link.mass = std::max(mass_per_area * segment.area, minimum_leaf_link_mass);

    link.mesh_vertices.clear();
    link.mesh_uvs = segment.uvs;
    link.mesh_face_vertex_counts.assign(segment.vertices.size() / 3, 3);
    link.mesh_face_vertex_indices.resize(segment.vertices.size());
    std::iota(link.mesh_face_vertex_indices.begin(), link.mesh_face_vertex_indices.end(), 0);
    for (const vec3 &vertex: segment.vertices) {
        link.mesh_vertices.push_back(worldToLocal(vertex, link.position, link.qw, link.qx, link.qy, link.qz));
    }

    // Second moments of the segment's surface
    vec3 mean_square = nullorigin;
    float total_area = 0;
    for (size_t i = 0; i + 2 < link.mesh_vertices.size(); i += 3) {
        const vec3 &a = link.mesh_vertices[i];
        const vec3 &b = link.mesh_vertices[i + 1];
        const vec3 &c = link.mesh_vertices[i + 2];
        const float area = 0.5f * cross(b - a, c - a).magnitude();
        total_area += area;
        mean_square = mean_square + area * meanSquareOverTriangle(a, b, c);
    }
    mean_square = mean_square / total_area;
    link.inertia_diagonal = boundLeafInertia(link.mass * unitInertia(mean_square));
}

// Share of a segment's length whose bending is given to the joint at the base of a blade of N segments. The hinges between segments each stand for one segment length of blade, half on either side; this makes the droop of a uniform blade
// under its own weight exactly that of a cantilever, w*L^4/(8*D), for any N.
float baseJointLengthShare(uint segment_count) {
    return float(2 * segment_count - 1) / float(4 * segment_count);
}

// Make the springs of the joints carry the weight beyond them in the rest pose
void preloadJoints(ArticulationData &data, const USDExportParameters &params) {
    // Mass beyond each joint, its own link included, and mass times position. Every parent precedes its children.
    std::vector<float> mass(data.links.size());
    std::vector<vec3> mass_moment(data.links.size());
    for (size_t i = data.links.size(); i-- > 0;) {
        mass[i] += data.links[i].mass;
        mass_moment[i] = mass_moment[i] + data.links[i].mass * data.links[i].position;
        const int parent = data.links[i].parent_link_index;
        if (parent >= 0) {
            mass[parent] += mass[i];
            mass_moment[parent] = mass_moment[parent] + mass_moment[i];
        }
    }
    for (USDJoint &joint: data.joints) {
        if (joint.is_fixed) {
            continue;
        }
        const USDLink &child = data.links.at(joint.child_link_index);
        if (!params.gravity_preload && !(params.leaf_bending_stiffness > 0.f && child.organ_type == ARTICULATION_LINK_LEAF)) {
            continue;
        }
        const vec3 anchor = child.position + rotateByQuaternion(child.qw, child.qx, child.qy, child.qz, joint.local_pos_child);
        const vec3 center_of_mass = mass_moment[joint.child_link_index] / mass[joint.child_link_index];
        const vec3 weight_moment = cross(center_of_mass - anchor, make_vec3(0, 0, -9.81f * mass[joint.child_link_index]));
        joint.spring_preload = rotateByQuaternion(child.qw, -child.qx, -child.qy, -child.qz, -1.f * weight_moment);
        // A hinge's spring only acts about its axis; its bearing carries the rest
        if (joint.is_hinge) {
            joint.spring_preload = make_vec3(0, joint.spring_preload.y, 0);
        }
        // Turned by half a turn or more, a spring would pull the other way round
        const float relaxed_angle = joint.spring_preload.magnitude() / joint.stiffness;
        if (relaxed_angle > 3.f) {
            helios_runtime_error("ERROR (PlantArchitecture USD export): Link " + child.name + " is too heavy for its joint: the spring would have to be wound by " + std::to_string(relaxed_angle) +
                                 " radians to hold it in the pose it was grown in. Increase USDExportParameters::" + (child.organ_type == ARTICULATION_LINK_LEAF ? "leaf_bending_stiffness or petiole_elastic_modulus." : "elastic_modulus or petiole_elastic_modulus."));
        }
    }
}

// Raise the damping of each joint to a fraction of the critical damping of what it carries, 2*sqrt(stiffness*inertia)
void applyDampingRatio(ArticulationData &data, float damping_ratio) {
    // Sums over the links beyond each joint, its own included, of mass, mass * position, and mass * distance^2 from the origin plus the link's own inertia. Double precision, because the inertia about a joint is a small difference of these.
    struct Sums {
        double mass = 0, x = 0, y = 0, z = 0, second = 0;
    };
    std::vector<Sums> sums(data.links.size());
    for (size_t i = data.links.size(); i-- > 0;) {
        const USDLink &link = data.links[i];
        const double m = link.mass, x = link.position.x, y = link.position.y, z = link.position.z;
        Sums &sum = sums[i];
        sum.mass += m;
        sum.x += m * x;
        sum.y += m * y;
        sum.z += m * z;
        sum.second += m * (x * x + y * y + z * z) + std::max({link.inertia_diagonal.x, link.inertia_diagonal.y, link.inertia_diagonal.z});
        if (link.parent_link_index >= 0) {
            Sums &parent = sums[link.parent_link_index];
            parent.mass += sum.mass;
            parent.x += sum.x;
            parent.y += sum.y;
            parent.z += sum.z;
            parent.second += sum.second;
        }
    }
    for (USDJoint &joint: data.joints) {
        if (joint.is_fixed) {
            continue;
        }
        const USDLink &child = data.links.at(joint.child_link_index);
        const vec3 anchor = child.position + rotateByQuaternion(child.qw, child.qx, child.qy, child.qz, joint.local_pos_child);
        const Sums &sum = sums[joint.child_link_index];
        const double ax = anchor.x, ay = anchor.y, az = anchor.z;
        const double inertia = std::max(0.0, sum.second - 2 * (ax * sum.x + ay * sum.y + az * sum.z) + sum.mass * (ax * ax + ay * ay + az * az));
        joint.damping = std::max(joint.damping, damping_ratio * 2.f * float(std::sqrt(joint.stiffness * inertia)));
    }
}

ArticulationData buildArticulationData(const PlantInstance &plant, const USDExportParameters &params, Context *context_ptr, const PlantArchitecture &plantarchitecture) {

    if (params.damping_time_constant < 0.f) {
        helios_runtime_error("ERROR (PlantArchitecture USD export): USDExportParameters::damping_time_constant must be non-negative, but " + std::to_string(params.damping_time_constant) + " was given.");
    }
    if (params.armature_stability_ratio <= 0.f) {
        helios_runtime_error("ERROR (PlantArchitecture USD export): USDExportParameters::armature_stability_ratio must be positive, but " + std::to_string(params.armature_stability_ratio) + " was given.");
    }
    if (params.physics_steps_per_second <= 0.f) {
        helios_runtime_error("ERROR (PlantArchitecture USD export): USDExportParameters::physics_steps_per_second must be positive, but " + std::to_string(params.physics_steps_per_second) + " was given.");
    }

    if (params.physx_solver_type != "TGS" && params.physx_solver_type != "PGS") {
        helios_runtime_error("ERROR (PlantArchitecture USD export): USDExportParameters::physx_solver_type must be \"TGS\" or \"PGS\", but \"" + params.physx_solver_type + "\" was given.");
    }
    if (!(params.contact_stiffness >= 0.f) || !std::isfinite(params.contact_stiffness)) {
        helios_runtime_error("ERROR (PlantArchitecture USD export): USDExportParameters::contact_stiffness must be non-negative and finite, but " + std::to_string(params.contact_stiffness) + " was given.");
    }
    if (!(params.contact_damping >= 0.f) || !std::isfinite(params.contact_damping)) {
        helios_runtime_error("ERROR (PlantArchitecture USD export): USDExportParameters::contact_damping must be non-negative and finite, but " + std::to_string(params.contact_damping) + " was given.");
    }
    if (!(params.max_joint_velocity >= 0.f) || !std::isfinite(params.max_joint_velocity)) {
        helios_runtime_error("ERROR (PlantArchitecture USD export): USDExportParameters::max_joint_velocity must be non-negative and finite, but " + std::to_string(params.max_joint_velocity) + " was given.");
    }
    if (!(params.damping_ratio >= 0.f) || !std::isfinite(params.damping_ratio)) {
        helios_runtime_error("ERROR (PlantArchitecture USD export): USDExportParameters::damping_ratio must be non-negative and finite, but " + std::to_string(params.damping_ratio) + " was given.");
    }
    if (params.leaf_segments == 0) {
        helios_runtime_error("ERROR (PlantArchitecture USD export): USDExportParameters::leaf_segments must be at least 1.");
    }
    if (!(params.leaf_bending_stiffness >= 0.f) || !std::isfinite(params.leaf_bending_stiffness)) {
        helios_runtime_error("ERROR (PlantArchitecture USD export): USDExportParameters::leaf_bending_stiffness must be non-negative and finite, but " + std::to_string(params.leaf_bending_stiffness) + " was given.");
    }
    if (params.leaf_segments > 1 && params.leaf_bending_stiffness == 0.f) {
        helios_runtime_error("ERROR (PlantArchitecture USD export): Dividing leaves into " + std::to_string(params.leaf_segments) + " segments needs USDExportParameters::leaf_bending_stiffness, the bending stiffness of the blade per unit width in N*m, to set the stiffness of the hinges between them.");
    }
    if (params.leaf_bending_stiffness > 0.f && !(params.organ_spring_stiffness > 0.f)) {
        helios_runtime_error("ERROR (PlantArchitecture USD export): USDExportParameters::organ_spring_stiffness must be positive, but " + std::to_string(params.organ_spring_stiffness) + " was given.");
    }
    if (!(params.petiole_elastic_modulus >= 0.f) || !std::isfinite(params.petiole_elastic_modulus)) {
        helios_runtime_error("ERROR (PlantArchitecture USD export): USDExportParameters::petiole_elastic_modulus must be non-negative and finite, but " + std::to_string(params.petiole_elastic_modulus) + " was given.");
    }
    const float petiole_modulus = params.petiole_elastic_modulus > 0.f ? params.petiole_elastic_modulus : params.elastic_modulus;
    // Leaves asked to be divided that have not been met yet
    std::set<uint> leaves_to_divide;
    if (params.segmented_leaf_objIDs.has_value()) {
        leaves_to_divide.insert(params.segmented_leaf_objIDs->begin(), params.segmented_leaf_objIDs->end());
    }

    ArticulationData data;

    std::map<std::pair<int, int>, int> last_internode_link_index;
    std::map<int, int> shoot_last_link_index;
    std::map<std::pair<int, int>, int> shoot_node_link_index;

    for (const auto &shoot : plant.shoot_tree) {

        int prev_internode_link = -1;
        vec3 last_internode_vertex;
        bool has_last_internode_vertex = false;

        // Compute total tube nodes/segments for this shoot's internode tube (for visual mesh extraction)
        int total_tube_nodes = 0;
        for (uint pi = 0; pi < shoot->shoot_internode_vertices.size(); pi++) {
            total_tube_nodes += static_cast<int>(shoot->shoot_internode_vertices[pi].size());
        }
        int total_tube_segments = std::max(0, total_tube_nodes - 1);
        int flat_node_offset = 0; // running offset into the flattened node array

        int shoot_parent_link = -1;
        if (shoot->parent_shoot_ID >= 0) {
            // Try exact node match first
            auto key = std::make_pair(shoot->parent_shoot_ID, static_cast<int>(shoot->parent_node_index));
            auto it = shoot_node_link_index.find(key);
            if (it != shoot_node_link_index.end()) {
                shoot_parent_link = it->second;
            } else {
                // Exact node was filtered out — fall back to nearest upstream link on the parent shoot
                auto shoot_it = shoot_last_link_index.find(shoot->parent_shoot_ID);
                if (shoot_it != shoot_last_link_index.end()) {
                    shoot_parent_link = shoot_it->second;
                }
                // If parent shoot produced no links at all, shoot_parent_link stays -1
                // and this child shoot will become a new root (or be skipped if no segments survive)
            }
        }

        for (uint phytomer_idx = 0; phytomer_idx < shoot->phytomers.size(); phytomer_idx++) {

            const auto &vertices = shoot->shoot_internode_vertices[phytomer_idx];
            const auto &radii = shoot->shoot_internode_radii[phytomer_idx];
            const auto &phytomer = shoot->phytomers[phytomer_idx];

            // Build list of segment vertex pairs, handling single-vertex phytomers
            // by using the previous phytomer's last vertex as the start point.
            // Also track the flat tube segment index for visual mesh extraction.
            std::vector<std::pair<vec3, vec3>> segment_pairs;
            std::vector<float> segment_radii;
            std::vector<int> segment_tube_indices; // flat tube segment index for each segment

            if (vertices.size() == 1 && has_last_internode_vertex) {
                // Vertex-sharing: segment between previous phytomer's last node and this node
                // In flat tube, that's segment (flat_node_offset - 1)
                segment_pairs.push_back({last_internode_vertex, vertices[0]});
                segment_radii.push_back(radii[0]);
                segment_tube_indices.push_back(flat_node_offset - 1);
            } else {
                for (int seg = 0; seg < static_cast<int>(vertices.size()) - 1; seg++) {
                    segment_pairs.push_back({vertices[seg], vertices[seg + 1]});
                    segment_radii.push_back(radii[seg]);
                    segment_tube_indices.push_back(flat_node_offset + seg);
                }
            }

            flat_node_offset += static_cast<int>(vertices.size());

            // Update last vertex for next phytomer's vertex sharing
            if (!vertices.empty()) {
                last_internode_vertex = vertices.back();
                has_last_internode_vertex = true;
            }

            for (int seg = 0; seg < static_cast<int>(segment_pairs.size()); seg++) {
                vec3 start = segment_pairs[seg].first;
                vec3 end = segment_pairs[seg].second;
                vec3 axis = end - start;
                float length = axis.magnitude();

                // Segments too short for a link are left out, and what grows on them hangs from the link below. The first one has none below it, so it is kept however short it is: without it, the lowest leaves of a plant with a
                // compressed crown would have nothing to hang from.
                float seg_radius = segment_radii[seg];
                const bool is_too_short = length < params.min_segment_length || seg_radius > length;
                if (!(seg_radius > 0.f) || !(length > 0.f) || (is_too_short && !data.links.empty())) {
                    continue;
                }

                vec3 midpoint = (start + end) * 0.5f;
                vec3 axis_normalized = axis / length;
                float half_len = length / 2.f;

                USDLink link;
                link.name = "S" + std::to_string(shoot->ID) + "_P" + std::to_string(phytomer_idx) + "_Seg" + std::to_string(seg);
                link.organ_type = ARTICULATION_LINK_INTERNODE;
                link.joint.type = PLANT_JOINT_INTERNODE;
                link.joint.shootID = shoot->ID;
                link.joint.node_index = phytomer_idx;
                link.source_objID = shoot->internode_tube_objID;
                link.position = midpoint;
                axisToQuaternion(axis_normalized, link.qw, link.qx, link.qy, link.qz);
                link.radius = seg_radius;
                link.half_length = half_len;
                link.mass = params.wood_density * computeCapsuleVolume(seg_radius, half_len);
                link.inertia_diagonal = computeCapsuleInertia(link.mass, seg_radius, half_len);

                // Extract visual mesh from tube geometry for this segment
                int tube_seg_idx = segment_tube_indices[seg];
                if (tube_seg_idx >= 0 && tube_seg_idx < total_tube_segments) {
                    buildTubeSegmentVisualMesh(context_ptr, shoot->internode_tube_objID,
                                               tube_seg_idx, total_tube_segments, data, link);
                }

                int parent_idx;
                if (prev_internode_link >= 0) {
                    parent_idx = prev_internode_link;
                } else if (shoot_parent_link >= 0) {
                    parent_idx = shoot_parent_link;
                } else {
                    parent_idx = -1;
                }
                link.parent_link_index = parent_idx;

                int this_link_idx = static_cast<int>(data.links.size());
                data.links.push_back(link);

                USDJoint joint;
                joint.child_link_index = this_link_idx;

                if (parent_idx < 0) {
                    joint.name = "WorldAnchor";
                    joint.parent_link_index = -1;
                    joint.local_pos_parent = start;
                    joint.local_pos_child = vec3(0, 0, -half_len);
                    // The world frame of the joint is unrotated, so the child frame is rotated back by the base segment's orientation
                    joint.local_rot1_w = link.qw;
                    joint.local_rot1_x = -link.qx;
                    joint.local_rot1_y = -link.qy;
                    joint.local_rot1_z = -link.qz;
                    joint.stiffness = 0;
                    joint.damping = 0;
                    joint.is_fixed = true;
                } else {
                    joint.name = "J_" + data.links[parent_idx].name + "_to_" + link.name;
                    joint.parent_link_index = parent_idx;
                    joint.local_pos_parent = vec3(0, 0, data.links[parent_idx].half_length);
                    computeJointLocalPosChild(data.links[parent_idx], data.links[this_link_idx], joint);

                    float avg_radius = (data.links[parent_idx].radius + seg_radius) / 2.f;
                    joint.stiffness = computeJointStiffness(params.elastic_modulus, avg_radius, length);
                    joint.damping = computeJointDamping(joint.stiffness, params.damping_time_constant);
                    joint.armature = computeJointArmature(joint.stiffness, params.armature_stability_ratio, params.physics_steps_per_second);
                    joint.is_fixed = false;
                    computeJointLocalRot1(data.links[parent_idx], data.links[this_link_idx], joint);
                }
                data.joints.push_back(joint);

                prev_internode_link = this_link_idx;
            }

            // Always record the best available link for this phytomer node, even if
            // all its segments were filtered. This ensures child shoots attaching at this
            // node can find the nearest upstream link.
            if (prev_internode_link >= 0) {
                last_internode_link_index[{shoot->ID, static_cast<int>(phytomer_idx)}] = prev_internode_link;
                shoot_node_link_index[{shoot->ID, static_cast<int>(phytomer_idx)}] = prev_internode_link;
                shoot_last_link_index[shoot->ID] = prev_internode_link;
            }

            // ---- Petioles (only if leaves are present) ---- //

            int internode_attach_link = prev_internode_link;

            for (uint petiole_idx = 0; petiole_idx < phytomer->petiole_vertices.size(); petiole_idx++) {

                // Skip petioles that have no attached leaves
                bool has_leaves = false;
                if (petiole_idx < phytomer->leaf_objIDs.size()) {
                    for (uint li = 0; li < phytomer->leaf_objIDs[petiole_idx].size(); li++) {
                        if (phytomer->leaf_objIDs[petiole_idx][li] != 0) {
                            has_leaves = true;
                            break;
                        }
                    }
                }
                if (!has_leaves) {
                    continue;
                }

                const auto &pet_verts = phytomer->petiole_vertices[petiole_idx];
                const auto &pet_radii = phytomer->petiole_radii[petiole_idx];
                int prev_petiole_link = -1;

                std::vector<OrganSegmentLink> petiole_segment_links;

                for (int seg = 0; seg < static_cast<int>(pet_verts.size()) - 1; seg++) {
                    vec3 start = pet_verts[seg];
                    vec3 end = pet_verts[seg + 1];
                    vec3 axis = end - start;
                    float length = axis.magnitude();

                    if (length < params.min_segment_length) {
                        continue;
                    }

                    float seg_radius = pet_radii[seg];
                    if (!(seg_radius > 0) || seg_radius > length) {
                        continue;
                    }

                    vec3 midpoint = (start + end) * 0.5f;
                    vec3 axis_normalized = axis / length;
                    float half_len = length / 2.f;

                    USDLink link;
                    link.name = "S" + std::to_string(shoot->ID) + "_P" + std::to_string(phytomer_idx) + "_Pet" + std::to_string(petiole_idx) + "_Seg" + std::to_string(seg);
                    link.organ_type = ARTICULATION_LINK_PETIOLE;
                    link.joint.type = PLANT_JOINT_PETIOLE;
                    link.joint.shootID = shoot->ID;
                    link.joint.node_index = phytomer_idx;
                    link.joint.petiole_index = petiole_idx;
                    if (petiole_idx < phytomer->petiole_objIDs.size()) {
                        link.source_objID = phytomer->petiole_objIDs[petiole_idx];
                    }
                    link.position = midpoint;
                    axisToQuaternion(axis_normalized, link.qw, link.qx, link.qy, link.qz);
                    link.radius = seg_radius;
                    link.half_length = half_len;
                    link.mass = params.wood_density * computeCapsuleVolume(seg_radius, half_len);
                    link.inertia_diagonal = computeCapsuleInertia(link.mass, seg_radius, half_len);

                    // Extract visual mesh for this segment of the petiole tube, transformed into
                    // the link's local frame. The petiole is a single tube object, so the segment
                    // is addressed by index the same way internode segments are above.
                    if (petiole_idx < phytomer->petiole_objIDs.size()) {
                        uint pet_objID = phytomer->petiole_objIDs[petiole_idx];
                        if (context_ptr->doesObjectExist(pet_objID)) {
                            // Take the segment count from the tube itself rather than from the
                            // centerline array: coincident nodes are dropped when the tube is
                            // built, so the two can disagree.
                            int total_petiole_segments = static_cast<int>(context_ptr->getTubeObjectNodeCount(pet_objID)) - 1;
                            if (seg < total_petiole_segments) {
                                buildTubeSegmentVisualMesh(context_ptr, pet_objID, seg, total_petiole_segments, data, link);
                            }
                        }
                    }

                    int parent_idx = (prev_petiole_link >= 0) ? prev_petiole_link : internode_attach_link;
                    // Skip if no valid parent link exists (e.g., all internode segments were filtered)
                    if (parent_idx < 0) {
                        continue;
                    }
                    link.parent_link_index = parent_idx;

                    int this_link_idx = static_cast<int>(data.links.size());
                    data.links.push_back(link);

                    USDJoint joint;
                    joint.name = "J_" + data.links[parent_idx].name + "_to_" + link.name;
                    joint.parent_link_index = parent_idx;
                    joint.child_link_index = this_link_idx;
                    joint.local_pos_parent = vec3(0, 0, data.links[parent_idx].half_length);
                    computeJointLocalPosChild(data.links[parent_idx], data.links[this_link_idx], joint);
                    float avg_radius = (data.links[parent_idx].radius + seg_radius) / 2.f;
                    joint.stiffness = computeJointStiffness(petiole_modulus, avg_radius, length);
                    joint.damping = computeJointDamping(joint.stiffness, params.damping_time_constant);
                    joint.armature = computeJointArmature(joint.stiffness, params.armature_stability_ratio, params.physics_steps_per_second);
                    joint.is_fixed = false;
                    computeJointLocalRot1(data.links[parent_idx], data.links[this_link_idx], joint);
                    data.joints.push_back(joint);

                    prev_petiole_link = this_link_idx;
                    petiole_segment_links.push_back({this_link_idx, start, end});
                }

                // ---- Leaves on this petiole ---- //

                if (petiole_idx < phytomer->leaf_bases.size()) {
                    for (uint leaf_idx = 0; leaf_idx < phytomer->leaf_bases[petiole_idx].size(); leaf_idx++) {

                        if (petiole_idx >= phytomer->leaf_objIDs.size() || leaf_idx >= phytomer->leaf_objIDs[petiole_idx].size()) {
                            continue;
                        }
                        uint leaf_objID = phytomer->leaf_objIDs[petiole_idx][leaf_idx];
                        if (leaf_objID == 0) {
                            continue;
                        }

                        if (!context_ptr->doesObjectExist(leaf_objID)) {
                            continue;
                        }

                        const float leaf_area = plantarchitecture.getLeafBladeArea(leaf_objID);
                        if (!(leaf_area > 0.f)) {
                            continue;
                        }
                        const float leaf_mass = std::max(params.leaf_mass_per_area * leaf_area, minimum_leaf_link_mass);

                        USDLink link;
                        link.name = "S" + std::to_string(shoot->ID) + "_P" + std::to_string(phytomer_idx) + "_Pet" + std::to_string(petiole_idx) + "_Leaf" + std::to_string(leaf_idx);
                        link.organ_type = ARTICULATION_LINK_LEAF;
                        // A leaf is carried by its petiole, or by the internode when it is sessile
                        link.joint.shootID = shoot->ID;
                        link.joint.node_index = phytomer_idx;
                        if (phytomer->petioleHasJoint(petiole_idx)) {
                            link.joint.type = PLANT_JOINT_PETIOLE;
                            link.joint.petiole_index = petiole_idx;
                        } else {
                            link.joint.type = PLANT_JOINT_INTERNODE;
                        }
                        link.source_objID = leaf_objID;
                        link.link_type = USD_LINK_MESH;
                        link.qw = 1; link.qx = 0; link.qy = 0; link.qz = 0;
                        link.radius = 0;
                        link.half_length = 0;
                        link.mass = leaf_mass;

                        vec3 unit_inertia;
                        link.position = buildMeshFromContextObject(context_ptr, leaf_objID, data, link, false, unit_inertia);
                        link.inertia_diagonal = boundLeafInertia(leaf_mass * unit_inertia);

                        const vec3 leaf_base = phytomer->leaf_bases[petiole_idx][leaf_idx];
                        int parent_idx = findNearestSegmentLink(petiole_segment_links, leaf_base, internode_attach_link);
                        // Skip if no valid parent link exists (e.g., all internode segments were filtered)
                        if (parent_idx < 0) {
                            continue;
                        }

                        // Divide the blade, if it is to bend and can be divided
                        const LeafPrototype &leaf_prototype = phytomer->phytomer_parameters.leaf.prototype;
                        const bool is_generic_blade = leaf_prototype.prototype_function == GenericLeafPrototype && leaf_prototype.OBJ_model_file.empty();
                        const bool divide = params.leaf_segments > 1 && (!params.segmented_leaf_objIDs.has_value() || leaves_to_divide.erase(leaf_objID) > 0);
                        DividedLeafBlade blade;
                        uint segment_count = 0;
                        if (params.leaf_bending_stiffness > 0.f && is_generic_blade) {
                            segment_count = divide ? params.leaf_segments : 1;
                            if (!divideLeafBlade(context_ptr, leaf_objID, segment_count, blade)) {
                                segment_count = 0;
                            } else if (segment_count > 1 && std::any_of(blade.segments.begin(), blade.segments.end(), [&](const LeafBladeSegment &segment) { return segment.length < params.min_segment_length; })) {
                                // Too small to be worth dividing. A blade is still measured in one piece for the stiffness of its joint.
                                blade = DividedLeafBlade();
                                segment_count = divideLeafBlade(context_ptr, leaf_objID, 1, blade) ? 1 : 0;
                            }
                        }
                        if (divide && segment_count == 0) {
                            data.undivided_leaf_count++;
                        }

                        float attachment_stiffness = params.organ_spring_stiffness;
                        float attachment_damping = params.organ_spring_damping;
                        if (params.leaf_bending_stiffness > 0.f) {
                            // The attachment, the stalk and the first part of the blade bend one after another, so their compliances add
                            float blade_length, blade_width, stalk_length;
                            if (segment_count > 0) {
                                blade_length = blade.segments.front().length;
                                blade_width = blade.segments.front().area / blade_length;
                                stalk_length = (blade.cut_centers.front() - leaf_base).magnitude();
                            } else {
                                // A blade of unknown layout reaches from its base to its farthest vertex
                                blade_length = 0.f;
                                for (const vec3 &vertex: link.mesh_vertices) {
                                    blade_length = std::max(blade_length, (vertex + link.position - leaf_base).magnitude());
                                }
                                if (!(blade_length > 0.f)) {
                                    helios_runtime_error("ERROR (PlantArchitecture USD export): Leaf object " + std::to_string(leaf_objID) + " has no length, so the stiffness of its joint cannot be found.");
                                }
                                blade_width = leaf_area / blade_length;
                                stalk_length = 0.f;
                            }
                            float compliance = baseJointLengthShare(std::max(segment_count, 1u)) * blade_length / (params.leaf_bending_stiffness * blade_width);
                            if (stalk_length > 0.f && data.links[parent_idx].organ_type == ARTICULATION_LINK_PETIOLE) {
                                compliance += 1.f / computeJointStiffness(petiole_modulus, data.links[parent_idx].radius, stalk_length);
                            }
                            compliance += 1.f / params.organ_spring_stiffness;
                            attachment_stiffness = 1.f / compliance;
                            attachment_damping = computeJointDamping(attachment_stiffness, params.damping_time_constant);
                        }

                        const std::string leaf_name = link.name;
                        const USDLink whole_leaf = link;
                        for (uint segment = 0; segment < std::max(segment_count, 1u); segment++) {
                            const bool is_divided = segment_count > 1;
                            if (is_divided) {
                                link = whole_leaf;
                                // The first segment keeps the name of the leaf
                                if (segment > 0) {
                                    link.name = leaf_name + "_Seg" + std::to_string(segment);
                                }
                                link.leaf_segment = segment;
                                link.leaf_segment_count = segment_count;
                                placeLeafSegment(blade, segment, params.leaf_mass_per_area, link);
                                for (uint v = 0; v < blade.vertex_segments.size(); v++) {
                                    if (blade.vertex_segments[v] == segment) {
                                        link.segment_vertices.push_back(v);
                                    }
                                }
                                if (segment > 0) {
                                    parent_idx = static_cast<int>(data.links.size()) - 1;
                                }
                            }
                            link.parent_link_index = parent_idx;

                            int this_link_idx = static_cast<int>(data.links.size());
                            data.links.push_back(link);

                            USDJoint joint;
                            joint.name = "J_" + data.links[parent_idx].name + "_to_" + link.name;
                            joint.parent_link_index = parent_idx;
                            joint.child_link_index = this_link_idx;
                            const vec3 pivot = segment == 0 ? leaf_base : blade.cut_centers[segment];
                            joint.local_pos_parent = worldToLocal(pivot, data.links[parent_idx].position, data.links[parent_idx].qw, data.links[parent_idx].qx, data.links[parent_idx].qy, data.links[parent_idx].qz);
                            computeJointLocalPosChild(data.links[parent_idx], data.links[this_link_idx], joint);
                            if (segment == 0) {
                                joint.stiffness = attachment_stiffness;
                                joint.damping = attachment_damping;
                            } else {
                                // Each hinge stands for the bending of the blade from the middle of one segment to the middle of the next
                                const LeafBladeSegment &inner = blade.segments[segment - 1];
                                const LeafBladeSegment &outer = blade.segments[segment];
                                const float hinge_width = (inner.area + outer.area) / (inner.length + outer.length);
                                joint.is_hinge = true;
                                joint.stiffness = params.leaf_bending_stiffness * hinge_width / (0.5f * (inner.length + outer.length));
                                joint.damping = computeJointDamping(joint.stiffness, params.damping_time_constant);
                            }
                            joint.armature = computeJointArmature(joint.stiffness, params.armature_stability_ratio, params.physics_steps_per_second);
                            joint.is_fixed = false;
                            computeJointLocalRot1(data.links[parent_idx], data.links[this_link_idx], joint);
                            data.joints.push_back(joint);
                        }
                    }
                }
            }

            // ---- Peduncles and inflorescences (only if flowers/fruit are present) ---- //

            for (uint petiole_idx = 0; petiole_idx < phytomer->floral_buds.size(); petiole_idx++) {
                for (uint bud_idx = 0; bud_idx < phytomer->floral_buds[petiole_idx].size(); bud_idx++) {

                    const auto &fbud = phytomer->floral_buds[petiole_idx][bud_idx];

                    // Skip buds that have no flowers or fruit
                    if (fbud.state != BUD_FRUITING && fbud.state != BUD_FLOWER_OPEN && fbud.state != BUD_FLOWER_CLOSED) {
                        continue;
                    }

                    int prev_peduncle_link = -1;
                    std::vector<OrganSegmentLink> peduncle_segment_links;
                    if (petiole_idx < phytomer->peduncle_vertices.size() && bud_idx < phytomer->peduncle_vertices[petiole_idx].size()) {

                        const auto &ped_verts = phytomer->peduncle_vertices[petiole_idx][bud_idx];
                        const auto &ped_radii = phytomer->peduncle_radii[petiole_idx][bud_idx];

                        for (int seg = 0; seg < static_cast<int>(ped_verts.size()) - 1; seg++) {
                            vec3 start = ped_verts[seg];
                            vec3 end = ped_verts[seg + 1];
                            vec3 axis = end - start;
                            float length = axis.magnitude();

                            if (length < params.min_segment_length) {
                                continue;
                            }

                            float seg_radius = ped_radii[seg];
                            if (!(seg_radius > 0) || seg_radius > length) {
                                continue;
                            }

                            vec3 midpoint = (start + end) * 0.5f;
                            vec3 axis_normalized = axis / length;
                            float half_len = length / 2.f;

                            USDLink link;
                            link.name = "S" + std::to_string(shoot->ID) + "_P" + std::to_string(phytomer_idx) + "_Ped" + std::to_string(petiole_idx) + "_B" + std::to_string(bud_idx) + "_Seg" + std::to_string(seg);
                            link.organ_type = ARTICULATION_LINK_PEDUNCLE;
                            link.joint.type = PLANT_JOINT_PEDUNCLE;
                            link.joint.shootID = shoot->ID;
                            link.joint.node_index = phytomer_idx;
                            link.joint.petiole_index = petiole_idx;
                            link.joint.bud_index = bud_idx;
                            // The peduncle is a single tube object however many segments it has, so every segment's link is built from it
                            if (!fbud.peduncle_objIDs.empty()) {
                                link.source_objID = fbud.peduncle_objIDs.front();
                            }
                            link.position = midpoint;
                            axisToQuaternion(axis_normalized, link.qw, link.qx, link.qy, link.qz);
                            link.radius = seg_radius;
                            link.half_length = half_len;
                            link.mass = params.wood_density * computeCapsuleVolume(seg_radius, half_len);
                            link.inertia_diagonal = computeCapsuleInertia(link.mass, seg_radius, half_len);

                            // Extract visual mesh from peduncle object, transforming to link's local frame
                            if (seg < static_cast<int>(fbud.peduncle_objIDs.size())) {
                                uint ped_objID = fbud.peduncle_objIDs[seg];
                                if (context_ptr->doesObjectExist(ped_objID)) {
                                    USDLink temp_link;
                                    vec3 unit_inertia; // not used: the link has that of its capsule
                                    temp_link.position = buildMeshFromContextObject(context_ptr, ped_objID, data, temp_link, false, unit_inertia);
                                    link.mesh_vertices.resize(temp_link.mesh_vertices.size());
                                    for (size_t vi = 0; vi < temp_link.mesh_vertices.size(); vi++) {
                                        vec3 world_pos = temp_link.mesh_vertices[vi] + temp_link.position;
                                        link.mesh_vertices[vi] = worldToLocal(world_pos, link.position, link.qw, link.qx, link.qy, link.qz);
                                    }
                                    link.mesh_uvs = std::move(temp_link.mesh_uvs);
                                    link.mesh_face_vertex_counts = std::move(temp_link.mesh_face_vertex_counts);
                                    link.mesh_face_vertex_indices = std::move(temp_link.mesh_face_vertex_indices);
                                    link.material_index = temp_link.material_index;
                                }
                            }

                            int parent_idx = (prev_peduncle_link >= 0) ? prev_peduncle_link : internode_attach_link;
                            // Skip if no valid parent link exists (e.g., all internode segments were filtered)
                            if (parent_idx < 0) {
                                continue;
                            }
                            link.parent_link_index = parent_idx;

                            int this_link_idx = static_cast<int>(data.links.size());
                            data.links.push_back(link);

                            USDJoint joint;
                            joint.name = "J_" + data.links[parent_idx].name + "_to_" + link.name;
                            joint.parent_link_index = parent_idx;
                            joint.child_link_index = this_link_idx;
                            joint.local_pos_parent = vec3(0, 0, data.links[parent_idx].half_length);
                            computeJointLocalPosChild(data.links[parent_idx], data.links[this_link_idx], joint);
                            float avg_radius = (data.links[parent_idx].radius + seg_radius) / 2.f;
                            joint.stiffness = computeJointStiffness(params.elastic_modulus, avg_radius, length);
                            joint.damping = computeJointDamping(joint.stiffness, params.damping_time_constant);
                            joint.armature = computeJointArmature(joint.stiffness, params.armature_stability_ratio, params.physics_steps_per_second);
                            joint.is_fixed = false;
                            computeJointLocalRot1(data.links[parent_idx], data.links[this_link_idx], joint);
                            data.joints.push_back(joint);

                            prev_peduncle_link = this_link_idx;
                            peduncle_segment_links.push_back({this_link_idx, start, end});
                        }
                    }

                    for (uint inf_idx = 0; inf_idx < fbud.inflorescence_bases.size(); inf_idx++) {

                        if (inf_idx >= fbud.inflorescence_objIDs.size() || fbud.inflorescence_objIDs[inf_idx] == 0) {
                            continue;
                        }

                        float organ_mass;
                        std::string organ_label;
                        if (fbud.state == BUD_FRUITING) {
                            organ_mass = params.fruit_mass;
                            organ_label = "Fruit";
                        } else if (fbud.state == BUD_FLOWER_OPEN || fbud.state == BUD_FLOWER_CLOSED) {
                            organ_mass = params.flower_mass;
                            organ_label = "Flower";
                        } else {
                            continue;
                        }

                        const vec3 organ_base = fbud.inflorescence_bases[inf_idx];
                        const int organ_attach = findNearestSegmentLink(peduncle_segment_links, organ_base, internode_attach_link);
                        // Skip if no valid parent link exists (e.g., all internode segments were filtered)
                        if (organ_attach < 0) {
                            continue;
                        }

                        uint organ_objID = fbud.inflorescence_objIDs[inf_idx];

                        USDLink link;
                        link.name = "S" + std::to_string(shoot->ID) + "_P" + std::to_string(phytomer_idx) + "_Ped" + std::to_string(petiole_idx) + "_B" + std::to_string(bud_idx) + "_" + organ_label + std::to_string(inf_idx);
                        link.organ_type = (fbud.state == BUD_FRUITING) ? ARTICULATION_LINK_FRUIT : ARTICULATION_LINK_FLOWER;
                        // A flower or fruit is carried by its own pedicel joint, or by its peduncle, or by the internode when the peduncle was not built
                        link.joint.shootID = shoot->ID;
                        link.joint.node_index = phytomer_idx;
                        if (phytomer->pedicelHasJoint(petiole_idx, bud_idx, inf_idx)) {
                            link.joint.type = PLANT_JOINT_PEDICEL;
                            link.joint.petiole_index = petiole_idx;
                            link.joint.bud_index = bud_idx;
                            link.joint.flower_index = inf_idx;
                        } else if (phytomer->peduncleHasJoint(petiole_idx, bud_idx)) {
                            link.joint.type = PLANT_JOINT_PEDUNCLE;
                            link.joint.petiole_index = petiole_idx;
                            link.joint.bud_index = bud_idx;
                        } else {
                            link.joint.type = PLANT_JOINT_INTERNODE;
                        }
                        link.source_objID = organ_objID;
                        link.link_type = USD_LINK_MESH;
                        link.qw = 1; link.qx = 0; link.qy = 0; link.qz = 0;
                        link.radius = 0;
                        link.half_length = 0;
                        link.mass = organ_mass;

                        vec3 unit_inertia;
                        link.position = buildMeshFromContextObject(context_ptr, organ_objID, data, link, link.organ_type == ARTICULATION_LINK_FRUIT, unit_inertia);
                        link.inertia_diagonal = organ_mass * unit_inertia;
                        link.parent_link_index = organ_attach;

                        int this_link_idx = static_cast<int>(data.links.size());
                        data.links.push_back(link);

                        USDJoint joint;
                        joint.name = "J_" + data.links[organ_attach].name + "_to_" + link.name;
                        joint.parent_link_index = organ_attach;
                        joint.child_link_index = this_link_idx;
                        joint.local_pos_parent = worldToLocal(organ_base, data.links[organ_attach].position, data.links[organ_attach].qw, data.links[organ_attach].qx, data.links[organ_attach].qy, data.links[organ_attach].qz);
                        computeJointLocalPosChild(data.links[organ_attach], data.links[this_link_idx], joint);
                        joint.stiffness = params.organ_spring_stiffness;
                        joint.damping = params.organ_spring_damping;
                        joint.armature = computeJointArmature(joint.stiffness, params.armature_stability_ratio, params.physics_steps_per_second);
                        joint.is_fixed = false;
                        computeJointLocalRot1(data.links[organ_attach], data.links[this_link_idx], joint);
                        data.joints.push_back(joint);
                    }
                }
            }
        }
    }

    if (params.leaf_segments > 1 && !leaves_to_divide.empty()) {
        helios_runtime_error("ERROR (PlantArchitecture USD export): Object " + std::to_string(*leaves_to_divide.begin()) + " in USDExportParameters::segmented_leaf_objIDs is not a leaf of the plant.");
    }
    preloadJoints(data, params);
    if (params.damping_ratio > 0.f) {
        applyDampingRatio(data, params.damping_ratio);
    }

    return data;
}

void writeUSDAHeader(std::ofstream &out, const std::string &default_prim) {
    out << "#usda 1.0\n";
    out << "(\n";
    out << "    defaultPrim = \"" << default_prim << "\"\n";
    out << "    metersPerUnit = 1.0\n";
    out << "    kilogramsPerUnit = 1.0\n";
    out << "    upAxis = \"Z\"\n";
    out << ")\n\n";
}

void writePhysicsScene(std::ofstream &out, const USDExportParameters &params) {
    out << "def PhysicsScene \"PhysicsScene\" (\n";
    out << "    prepend apiSchemas = [\"PhysxSceneAPI\"]\n";
    out << ")\n";
    out << "{\n";
    out << "    vector3f physics:gravityDirection = (0, 0, -1)\n";
    out << "    float physics:gravityMagnitude = 9.81\n";
    out << "    bool physxScene:enableGPUDynamics = true\n";
    out << "    uniform token physxScene:broadphaseType = \"GPU\"\n";
    out << "    uniform token physxScene:solverType = \"" << params.physx_solver_type << "\"\n";
    out << "}\n\n";
}

void writePhysicsMaterial(std::ofstream &out, const USDExportParameters &params,
                          const std::string &indent) {
    out << indent << "def Scope \"PhysicsMaterials\"\n";
    out << indent << "{\n";
    out << indent << "    def Material \"WoodMaterial\" (\n";
    out << indent << "        prepend apiSchemas = [\"PhysicsMaterialAPI\"]\n";
    out << indent << "    )\n";
    out << indent << "    {\n";
    out << indent << "        float physics:staticFriction = " << params.static_friction << "\n";
    out << indent << "        float physics:dynamicFriction = " << params.dynamic_friction << "\n";
    out << indent << "        float physics:restitution = " << params.restitution << "\n";
    out << indent << "    }\n";
    if (params.contact_stiffness > 0.f) {
        out << indent << "    def Material \"SoftTissueMaterial\" (\n";
        out << indent << "        prepend apiSchemas = [\"PhysicsMaterialAPI\", \"PhysxMaterialAPI\"]\n";
        out << indent << "    )\n";
        out << indent << "    {\n";
        out << indent << "        float physics:staticFriction = " << params.static_friction << "\n";
        out << indent << "        float physics:dynamicFriction = " << params.dynamic_friction << "\n";
        out << indent << "        float physics:restitution = " << params.restitution << "\n";
        out << indent << "        float physxMaterial:compliantContactStiffness = " << params.contact_stiffness << "\n";
        out << indent << "        float physxMaterial:compliantContactDamping = " << params.contact_damping << "\n";
        out << indent << "    }\n";
    }
    out << indent << "}\n\n";
}

// Compute smooth per-vertex normals in faceVarying layout (one entry per face-vertex).
// For each vertex, the normal is the area-weighted average of the normals of all faces
// that share that vertex — this produces smooth shading across curved surfaces like tubes.
// The result buffer has exactly sum(faceVertexCounts) entries, matching the faceVarying
// interpolation contract required by USD and Isaac Sim.
std::vector<vec3> computeFaceVaryingNormals(const std::vector<vec3> &verts,
                                             const std::vector<int> &face_vertex_counts,
                                             const std::vector<int> &face_vertex_indices) {

    // Accumulate area-weighted face normals per vertex
    std::vector<vec3> vertex_normals(verts.size(), make_vec3(0, 0, 0));

    size_t idx_offset = 0;
    for (int count : face_vertex_counts) {
        if (count >= 3 && idx_offset + 2 < face_vertex_indices.size()) {
            vec3 v0 = verts[face_vertex_indices[idx_offset + 0]];
            vec3 v1 = verts[face_vertex_indices[idx_offset + 1]];
            vec3 v2 = verts[face_vertex_indices[idx_offset + 2]];
            // Cross product is proportional to face area — area-weighting comes for free
            vec3 weighted_normal = cross(v1 - v0, v2 - v0);
            for (int k = 0; k < count; k++) {
                int vi = face_vertex_indices[idx_offset + k];
                if (vi >= 0 && vi < static_cast<int>(vertex_normals.size())) {
                    vertex_normals[vi] = vertex_normals[vi] + weighted_normal;
                }
            }
        }
        idx_offset += static_cast<size_t>(count);
    }

    // Normalize accumulated vertex normals
    for (auto &n : vertex_normals) {
        float len = n.magnitude();
        if (len > 1e-10f) {
            n = n / len;
        } else {
            n = make_vec3(0, 0, 1);  // degenerate vertex — emit up-vector
        }
    }

    // Build faceVarying buffer: one entry per face-vertex
    std::vector<vec3> normals;
    normals.reserve(face_vertex_indices.size());
    for (int vi : face_vertex_indices) {
        if (vi >= 0 && vi < static_cast<int>(vertex_normals.size())) {
            normals.push_back(vertex_normals[vi]);
        } else {
            normals.push_back(make_vec3(0, 0, 1));
        }
    }

    return normals;
}

// Build indexed primvar: deduplicate values and return (unique_values, indices).
// Reduces file size and satisfies the IndexedPrimvarChecker requirement.
template <typename T>
std::pair<std::vector<T>, std::vector<int>> buildIndexedPrimvar(const std::vector<T> &values) {
    std::vector<T> unique_vals;
    std::vector<int> indices;
    indices.reserve(values.size());

    // Simple linear search — meshes are small enough that this is fine
    for (const auto &v : values) {
        int found = -1;
        for (int i = 0; i < static_cast<int>(unique_vals.size()); i++) {
            if (unique_vals[i].x == v.x && unique_vals[i].y == v.y && unique_vals[i].z == v.z) {
                found = i; break;
            }
        }
        if (found < 0) {
            found = static_cast<int>(unique_vals.size());
            unique_vals.push_back(v);
        }
        indices.push_back(found);
    }
    return {unique_vals, indices};
}

// Specialisation for vec2 (UVs) — no z component
std::pair<std::vector<vec2>, std::vector<int>> buildIndexedPrimvarVec2(const std::vector<vec2> &values) {
    std::vector<vec2> unique_vals;
    std::vector<int> indices;
    indices.reserve(values.size());
    for (const auto &v : values) {
        int found = -1;
        for (int i = 0; i < static_cast<int>(unique_vals.size()); i++) {
            if (unique_vals[i].x == v.x && unique_vals[i].y == v.y) { found = i; break; }
        }
        if (found < 0) { found = static_cast<int>(unique_vals.size()); unique_vals.push_back(v); }
        indices.push_back(found);
    }
    return {unique_vals, indices};
}

void writeMeshGeometry(std::ofstream &out, const USDLink &link,
                       const std::vector<USDMaterial> &materials, const std::string &inner2,
                       const std::string &plant_prim) {
    // Points
    out << inner2 << "point3f[] points = [\n";
    for (size_t i = 0; i < link.mesh_vertices.size(); i++) {
        out << inner2 << "    (" << link.mesh_vertices[i].x << ", " << link.mesh_vertices[i].y << ", " << link.mesh_vertices[i].z << ")";
        if (i + 1 < link.mesh_vertices.size()) out << ",";
        out << "\n";
    }
    out << inner2 << "]\n";

    // Extent (bounding box) — required by ExtentsChecker
    if (!link.mesh_vertices.empty()) {
        float xmin = link.mesh_vertices[0].x, xmax = xmin;
        float ymin = link.mesh_vertices[0].y, ymax = ymin;
        float zmin = link.mesh_vertices[0].z, zmax = zmin;
        for (const auto &v : link.mesh_vertices) {
            xmin = std::min(xmin, v.x); xmax = std::max(xmax, v.x);
            ymin = std::min(ymin, v.y); ymax = std::max(ymax, v.y);
            zmin = std::min(zmin, v.z); zmax = std::max(zmax, v.z);
        }
        out << inner2 << "float3[] extent = [(" << xmin << ", " << ymin << ", " << zmin
            << "), (" << xmax << ", " << ymax << ", " << zmax << ")]\n";
    }

    out << inner2 << "int[] faceVertexCounts = [";
    for (size_t i = 0; i < link.mesh_face_vertex_counts.size(); i++) {
        if (i > 0) out << ", ";
        out << link.mesh_face_vertex_counts[i];
    }
    out << "]\n";

    out << inner2 << "int[] faceVertexIndices = [";
    for (size_t i = 0; i < link.mesh_face_vertex_indices.size(); i++) {
        if (i > 0) out << ", ";
        out << link.mesh_face_vertex_indices[i];
    }
    out << "]\n";

    // Normals — indexed faceVarying
    std::vector<vec3> normals = computeFaceVaryingNormals(link.mesh_vertices, link.mesh_face_vertex_counts, link.mesh_face_vertex_indices);
    if (!normals.empty()) {
        auto [unique_normals, normal_indices] = buildIndexedPrimvar(normals);
        out << inner2 << "normal3f[] primvars:normals = [";
        for (size_t i = 0; i < unique_normals.size(); i++) {
            if (i > 0) out << ", ";
            out << "(" << unique_normals[i].x << ", " << unique_normals[i].y << ", " << unique_normals[i].z << ")";
        }
        out << "] (\n";
        out << inner2 << "    interpolation = \"faceVarying\"\n";
        out << inner2 << ")\n";
        out << inner2 << "int[] primvars:normals:indices = [";
        for (size_t i = 0; i < normal_indices.size(); i++) {
            if (i > 0) out << ", ";
            out << normal_indices[i];
        }
        out << "]\n";
    }

    // UVs — indexed vertex
    if (!link.mesh_uvs.empty()) {
        auto [unique_uvs, uv_indices] = buildIndexedPrimvarVec2(link.mesh_uvs);
        out << inner2 << "texCoord2f[] primvars:st = [";
        for (size_t i = 0; i < unique_uvs.size(); i++) {
            if (i > 0) out << ", ";
            out << "(" << unique_uvs[i].x << ", " << unique_uvs[i].y << ")";
        }
        out << "] (\n";
        out << inner2 << "    interpolation = \"vertex\"\n";
        out << inner2 << ")\n";
        out << inner2 << "int[] primvars:st:indices = [";
        for (size_t i = 0; i < uv_indices.size(); i++) {
            if (i > 0) out << ", ";
            out << uv_indices[i];
        }
        out << "]\n";
    }

    if (link.material_index >= 0 && link.material_index < static_cast<int>(materials.size())) {
        out << inner2 << "rel material:binding = </" << plant_prim << "/Materials/" << materials[link.material_index].name << ">\n";
    }
}

// Checked before the output file is opened, so a failed export does not leave a truncated file behind.
void checkUSDTextureFilesExist(const std::vector<USDMaterial> &materials, const std::string &caller) {
    for (const auto &mat : materials) {
        if (!mat.texture_file.empty() && !std::filesystem::exists(mat.texture_file)) {
            helios_runtime_error("ERROR (PlantArchitecture::" + caller + "): Texture file " + mat.texture_file +
                                 " used by the plant does not exist, so it cannot be copied beside the USD file. Make sure the texture file exists, or remove the texture from the primitives that use it, before exporting.");
        }
    }
}

// Texture files must exist; call checkUSDTextureFilesExist() first.
void writeVisualMaterials(std::ofstream &out, const std::vector<USDMaterial> &materials,
                          const std::string &output_dir, const std::string &plant_prim,
                          const std::string &indent) {
    if (materials.empty()) {
        return;
    }

    std::string inner = indent + "    ";
    std::string inner2 = inner + "    ";
    std::string inner3 = inner2 + "    ";

    out << indent << "def Scope \"Materials\"\n";
    out << indent << "{\n";

    // Copy texture files into a "textures" subdirectory beside the output file
    // so the USDA is self-contained and portable to other machines.
    std::filesystem::path tex_dir = std::filesystem::path(output_dir) / "textures";
    bool textures_copied = false;

    for (const auto &mat : materials) {
        std::string tex_path;
        if (!mat.texture_file.empty()) {
            std::filesystem::path src(mat.texture_file);
            if (!textures_copied) {
                std::filesystem::create_directories(tex_dir);
                textures_copied = true;
            }
            std::filesystem::path dst = tex_dir / src.filename();
            // Only copy if source and destination differ
            if (!std::filesystem::exists(dst) || !std::filesystem::equivalent(src, dst)) {
                std::filesystem::copy_file(src, dst, std::filesystem::copy_options::overwrite_existing);
            }
            // USD relative path anchored to the file location
            tex_path = "./textures/" + src.filename().string();
        }

        // The normal map is written from the Context's decoded normals, so that a bump map, a strength or a DirectX map comes out as the tangent-space (OpenGL) normal map UsdPreviewSurface expects
        std::string normal_path;
        if (mat.normal_map) {
            if (!textures_copied) {
                std::filesystem::create_directories(tex_dir);
                textures_copied = true;
            }
            const std::string normal_name = mat.name + "_normal.png";
            const int width = mat.normal_map->resolution.x;
            const int height = mat.normal_map->resolution.y;
            std::vector<RGBAcolor> pixels(size_t(width) * size_t(height));
            for (int row = 0; row < height; row++) {
                for (int column = 0; column < width; column++) {
                    const vec3 n = mat.normal_map->getNormal(column, row);
                    pixels[size_t(row) * size_t(width) + size_t(column)] = make_RGBAcolor(0.5f * n.x + 0.5f, 0.5f * n.y + 0.5f, 0.5f * n.z + 0.5f, 1.f);
                }
            }
            writePNG((tex_dir / normal_name).string(), uint(width), uint(height), pixels);
            normal_path = "./textures/" + normal_name;
        }

        std::string mat_base = "/" + plant_prim + "/Materials/" + mat.name;

        out << inner << "def Material \"" << mat.name << "\"\n";
        out << inner << "{\n";

        out << inner2 << "token outputs:surface.connect = <" << mat_base << "/PreviewSurface.outputs:surface>\n";
        out << "\n";

        out << inner2 << "def Shader \"PreviewSurface\"\n";
        out << inner2 << "{\n";
        out << inner3 << "uniform token info:id = \"UsdPreviewSurface\"\n";
        out << inner3 << "color3f inputs:diffuseColor = (" << mat.color.r << ", " << mat.color.g << ", " << mat.color.b << ")\n";

        if (!tex_path.empty()) {
            out << inner3 << "color3f inputs:diffuseColor.connect = <" << mat_base << "/DiffuseTexture.outputs:rgb>\n";
            out << inner3 << "float inputs:opacity.connect = <" << mat_base << "/DiffuseTexture.outputs:a>\n";
            out << inner3 << "float inputs:opacityThreshold = 0.5\n";
        }

        if (!normal_path.empty()) {
            out << inner3 << "normal3f inputs:normal.connect = <" << mat_base << "/NormalTexture.outputs:rgb>\n";
        }
        out << inner3 << "float inputs:roughness = 0.8\n";
        out << inner3 << "float inputs:metallic = 0.0\n";
        out << inner3 << "token outputs:surface\n";
        out << inner2 << "}\n";

        if (!tex_path.empty()) {
            out << "\n";
            out << inner2 << "def Shader \"DiffuseTexture\"\n";
            out << inner2 << "{\n";
            out << inner3 << "uniform token info:id = \"UsdUVTexture\"\n";
            out << inner3 << "asset inputs:file = @" << tex_path << "@\n";
            out << inner3 << "float2 inputs:st.connect = <" << mat_base << "/TexCoordReader.outputs:result>\n";
            out << inner3 << "token inputs:wrapS = \"repeat\"\n";
            out << inner3 << "token inputs:wrapT = \"repeat\"\n";
            out << inner3 << "float3 outputs:rgb\n";
            out << inner3 << "float outputs:a\n";
            out << inner2 << "}\n";
            out << "\n";
            out << inner2 << "def Shader \"TexCoordReader\"\n";
            out << inner2 << "{\n";
            out << inner3 << "uniform token info:id = \"UsdPrimvarReader_float2\"\n";
            out << inner3 << "string inputs:varname = \"st\"\n";
            out << inner3 << "float2 outputs:result\n";
            out << inner2 << "}\n";
        }

        if (!normal_path.empty()) {
            out << "\n";
            out << inner2 << "def Shader \"NormalTexture\"\n";
            out << inner2 << "{\n";
            out << inner3 << "uniform token info:id = \"UsdUVTexture\"\n";
            out << inner3 << "asset inputs:file = @" << normal_path << "@\n";
            out << inner3 << "token inputs:sourceColorSpace = \"raw\"\n";
            out << inner3 << "float4 inputs:scale = (2, 2, 2, 1)\n";
            out << inner3 << "float4 inputs:bias = (-1, -1, -1, 0)\n";
            out << inner3 << "float2 inputs:st.connect = <" << mat_base << "/" << (tex_path.empty() ? "NormalTexCoordReader" : "TexCoordReader") << ".outputs:result>\n";
            out << inner3 << "token inputs:wrapS = \"repeat\"\n";
            out << inner3 << "token inputs:wrapT = \"repeat\"\n";
            out << inner3 << "float3 outputs:rgb\n";
            out << inner2 << "}\n";
            if (tex_path.empty()) {
                out << "\n";
                out << inner2 << "def Shader \"NormalTexCoordReader\"\n";
                out << inner2 << "{\n";
                out << inner3 << "uniform token info:id = \"UsdPrimvarReader_float2\"\n";
                out << inner3 << "string inputs:varname = \"st\"\n";
                out << inner3 << "float2 outputs:result\n";
                out << inner2 << "}\n";
            }
        }

        out << inner << "}\n";
    }

    out << indent << "}\n\n";
}

void writeLinkPrim(std::ofstream &out, const USDLink &link, const std::vector<USDMaterial> &materials,
                   const USDExportParameters &params, const std::string &plant_prim, const std::string &indent) {
    out << indent << "def Xform \"" << link.name << "\" (\n";
    out << indent << "    prepend apiSchemas = [\"PhysicsRigidBodyAPI\", \"PhysicsMassAPI\"]\n";
    out << indent << ")\n";
    out << indent << "{\n";

    std::string inner = indent + "    ";
    std::string inner2 = inner + "    ";

    out << std::fixed << std::setprecision(6);
    out << inner << "float3 xformOp:translate = (" << link.position.x << ", " << link.position.y << ", " << link.position.z << ")\n";
    out << inner << "quatf xformOp:orient = (" << link.qw << ", " << link.qx << ", " << link.qy << ", " << link.qz << ")\n";
    out << inner << "uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:orient\"]\n";

    // Enforce a minimum mass so PhysX doesn't get a zero-mass rigid body
    float written_mass = std::max(link.mass, 1e-6f);
    // Small leaves weigh a few milligrams, which 6 fixed decimals would round
    out << std::defaultfloat << std::setprecision(9);
    out << inner << "float physics:mass = " << written_mass << "\n";
    // A link's origin is its center of mass. Without this, PhysX takes the center of the collision shape, which for a curved leaf can be centimeters away.
    out << inner << "point3f physics:centerOfMass = (0, 0, 0)\n";
    out << std::fixed << std::setprecision(6);

    // Only author diagonalInertia + principalAxes when all components are large enough
    // to survive 6-decimal formatting. When omitted, PhysX auto-computes from the collision shape.
    float inertia_floor = 1e-6f;
    bool has_positive_inertia = link.inertia_diagonal.x > inertia_floor
                             && link.inertia_diagonal.y > inertia_floor
                             && link.inertia_diagonal.z > inertia_floor;
    if (has_positive_inertia) {
        out << inner << "float3 physics:diagonalInertia = (" << link.inertia_diagonal.x << ", " << link.inertia_diagonal.y << ", " << link.inertia_diagonal.z << ")\n";
        out << inner << "quatf physics:principalAxes = (1, 0, 0, 0)\n";
    }

    out << "\n";

    const bool has_soft_contact = params.contact_stiffness > 0.f && link.organ_type != ARTICULATION_LINK_FRUIT;
    std::string phys_mat_path = "</" + plant_prim + "/PhysicsMaterials/" + (has_soft_contact ? "SoftTissueMaterial>" : "WoodMaterial>");

    if (link.link_type == USD_LINK_MESH && !link.mesh_vertices.empty()) {
        // Visual mesh for rendering
        out << inner << "def Mesh \"Visual\" (\n";
        out << inner << "    prepend apiSchemas = [\"MaterialBindingAPI\"]\n";
        out << inner << ")\n";
        out << inner << "{\n";
        out << inner2 << "uniform token subdivisionScheme = \"none\"\n";
        out << inner2 << "bool doubleSided = 1\n";
        writeMeshGeometry(out, link, materials, inner2, plant_prim);
        out << inner << "}\n\n";

        // Collision mesh for physics (convex hull approximation, hidden from rendering)
        out << inner << "def Mesh \"Collision\" (\n";
        out << inner << "    prepend apiSchemas = [\"MaterialBindingAPI\", \"PhysicsCollisionAPI\", \"PhysicsMeshCollisionAPI\", \"PhysxCollisionAPI\"]\n";
        out << inner << ")\n";
        out << inner << "{\n";
        out << inner2 << "uniform token subdivisionScheme = \"none\"\n";
        out << inner2 << "uniform token purpose = \"guide\"\n";

        out << inner2 << "point3f[] points = [\n";
        for (size_t i = 0; i < link.mesh_vertices.size(); i++) {
            out << inner2 << "    (" << link.mesh_vertices[i].x << ", " << link.mesh_vertices[i].y << ", " << link.mesh_vertices[i].z << ")";
            if (i + 1 < link.mesh_vertices.size()) out << ",";
            out << "\n";
        }
        out << inner2 << "]\n";

        // Extent for collision mesh
        {
            float xmin = link.mesh_vertices[0].x, xmax = xmin;
            float ymin = link.mesh_vertices[0].y, ymax = ymin;
            float zmin = link.mesh_vertices[0].z, zmax = zmin;
            for (const auto &v : link.mesh_vertices) {
                xmin = std::min(xmin, v.x); xmax = std::max(xmax, v.x);
                ymin = std::min(ymin, v.y); ymax = std::max(ymax, v.y);
                zmin = std::min(zmin, v.z); zmax = std::max(zmax, v.z);
            }
            out << inner2 << "float3[] extent = [(" << xmin << ", " << ymin << ", " << zmin
                << "), (" << xmax << ", " << ymax << ", " << zmax << ")]\n";
        }

        out << inner2 << "int[] faceVertexCounts = [";
        for (size_t i = 0; i < link.mesh_face_vertex_counts.size(); i++) {
            if (i > 0) out << ", ";
            out << link.mesh_face_vertex_counts[i];
        }
        out << "]\n";

        out << inner2 << "int[] faceVertexIndices = [";
        for (size_t i = 0; i < link.mesh_face_vertex_indices.size(); i++) {
            if (i > 0) out << ", ";
            out << link.mesh_face_vertex_indices[i];
        }
        out << "]\n";

        out << inner2 << "uniform token physics:approximation = \"convexHull\"\n";
        out << inner2 << "rel material:binding:physics = " << phys_mat_path << "\n";
        out << inner << "}\n";
    } else if (link.link_type == USD_LINK_CAPSULE) {
        // Visual mesh (if available from tube geometry)
        if (!link.mesh_vertices.empty()) {
            out << inner << "def Mesh \"Visual\" (\n";
            out << inner << "    prepend apiSchemas = [\"MaterialBindingAPI\"]\n";
            out << inner << ")\n";
            out << inner << "{\n";
            out << inner2 << "uniform token subdivisionScheme = \"none\"\n";
            out << inner2 << "bool doubleSided = 1\n";
            writeMeshGeometry(out, link, materials, inner2, plant_prim);
            out << inner << "}\n\n";
        }

        // Collision capsule (hidden from rendering)
        out << inner << "def Capsule \"Collision\" (\n";
        out << inner << "    prepend apiSchemas = [\"MaterialBindingAPI\", \"PhysicsCollisionAPI\"]\n";
        out << inner << ")\n";
        out << inner << "{\n";
        out << inner << "    uniform token purpose = \"guide\"\n";
        out << inner << "    double radius = " << link.radius << "\n";
        out << inner << "    double height = " << (2.f * link.half_length) << "\n";
        out << inner << "    uniform token axis = \"Z\"\n";
        out << inner << "    rel material:binding:physics = " << phys_mat_path << "\n";
        out << inner << "}\n";
    }

    out << indent << "}\n";
}

void writeFixedJoint(std::ofstream &out, const USDJoint &joint, const std::vector<USDLink> &links, const std::string &plant_prim, const std::string &indent) {
    out << indent << "def PhysicsFixedJoint \"" << joint.name << "\"\n";
    out << indent << "{\n";

    std::string inner = indent + "    ";
    out << std::fixed << std::setprecision(6);
    out << inner << "rel physics:body1 = </" << plant_prim << "/Links/" << links[joint.child_link_index].name << ">\n";
    out << inner << "point3f physics:localPos0 = (" << joint.local_pos_parent.x << ", " << joint.local_pos_parent.y << ", " << joint.local_pos_parent.z << ")\n";
    out << inner << "point3f physics:localPos1 = (" << joint.local_pos_child.x << ", " << joint.local_pos_child.y << ", " << joint.local_pos_child.z << ")\n";
    out << inner << "quatf physics:localRot0 = (1, 0, 0, 0)\n";
    out << inner << "quatf physics:localRot1 = (" << joint.local_rot1_w << ", " << joint.local_rot1_x << ", " << joint.local_rot1_y << ", " << joint.local_rot1_z << ")\n";
    out << inner << "bool physics:collisionEnabled = false\n";
    out << indent << "}\n";
}

// Segment and organ joints are generic (D6) joints: translation locked, a spring-damper drive on each rotation axis.
// A PhysicsSphericalJoint cannot carry the springs, since "angular" drives and "cone" limit instances are not defined
// for it and PhysX ignores them.
void writeSprungJoint(std::ofstream &out, const USDJoint &joint, const USDExportParameters &params, const std::vector<USDLink> &links, const std::string &plant_prim, const std::string &indent) {
    out << indent << "def PhysicsJoint \"" << joint.name << "\" (\n";
    out << indent << "    prepend apiSchemas = [\"PhysxJointAPI\", \"PhysicsLimitAPI:transX\", \"PhysicsLimitAPI:transY\", \"PhysicsLimitAPI:transZ\", \"PhysicsLimitAPI:rotX\", \"PhysicsLimitAPI:rotY\", \"PhysicsDriveAPI:rotX\", "
           "\"PhysicsDriveAPI:rotY\", \"PhysicsDriveAPI:rotZ\"]\n";
    out << indent << ")\n";
    out << indent << "{\n";

    std::string inner = indent + "    ";
    out << std::fixed << std::setprecision(6);
    out << inner << "rel physics:body0 = </" << plant_prim << "/Links/" << links[joint.parent_link_index].name << ">\n";
    out << inner << "rel physics:body1 = </" << plant_prim << "/Links/" << links[joint.child_link_index].name << ">\n";
    out << inner << "point3f physics:localPos0 = (" << joint.local_pos_parent.x << ", " << joint.local_pos_parent.y << ", " << joint.local_pos_parent.z << ")\n";
    out << inner << "point3f physics:localPos1 = (" << joint.local_pos_child.x << ", " << joint.local_pos_child.y << ", " << joint.local_pos_child.z << ")\n";
    out << inner << "quatf physics:localRot0 = (1, 0, 0, 0)\n";
    out << inner << "quatf physics:localRot1 = (" << joint.local_rot1_w << ", " << joint.local_rot1_x << ", " << joint.local_rot1_y << ", " << joint.local_rot1_z << ")\n";
    out << inner << "bool physics:collisionEnabled = false\n";

    // Thin segments have stiffness, damping and armature values far below what fixed 6-decimal output can represent
    out << std::defaultfloat << std::setprecision(9);
    out << inner << "float physxJoint:armature = " << joint.armature << "\n";
    if (params.max_joint_velocity > 0.f) {
        out << inner << "float physxJoint:maxJointVelocity = " << params.max_joint_velocity << "\n";
    }

    out << "\n";

    // Lock translation: a limit with low > high locks the axis
    for (const char *axis: {"transX", "transY", "transZ"}) {
        out << inner << "float limit:" << axis << ":physics:low = 1\n";
        out << inner << "float limit:" << axis << ":physics:high = -1\n";
    }
    // Limit bending. The joint frame is the parent link's frame, whose Z axis runs along the segment, so X and Y are
    // the bending axes. Twist about Z is left unlimited.
    for (const char *axis: {"rotX", "rotY"}) {
        out << inner << "float limit:" << axis << ":physics:low = -60\n";
        out << inner << "float limit:" << axis << ":physics:high = 60\n";
    }

    out << "\n";

    // Spring-damper drives restoring the rest pose. USD angular drives are per degree. A preloaded spring is relaxed at the angle where it no longer carries the weight beyond the joint. The joint frame is that of the parent link.
    const float rad_per_deg = PI_F / 180.f;
    const USDLink &parent = links[joint.parent_link_index];
    const USDLink &child = links[joint.child_link_index];
    const vec3 preload_world = rotateByQuaternion(child.qw, child.qx, child.qy, child.qz, joint.spring_preload);
    const vec3 preload = rotateByQuaternion(parent.qw, -parent.qx, -parent.qy, -parent.qz, preload_world);
    for (const auto &[axis, axis_preload]: {std::pair<const char *, float>{"rotX", preload.x}, {"rotY", preload.y}, {"rotZ", preload.z}}) {
        out << inner << "uniform token drive:" << axis << ":physics:type = \"force\"\n";
        out << inner << "float drive:" << axis << ":physics:stiffness = " << joint.stiffness * rad_per_deg << "\n";
        out << inner << "float drive:" << axis << ":physics:damping = " << joint.damping * rad_per_deg << "\n";
        out << inner << "float drive:" << axis << ":physics:targetPosition = " << (axis_preload == 0.f ? 0.f : axis_preload / (joint.stiffness * rad_per_deg)) << "\n";
    }
    out << std::fixed << std::setprecision(6);

    out << indent << "}\n";
}

// Hinge between two segments of a leaf blade, about the y-axis of the outer one
void writeHingeJoint(std::ofstream &out, const USDJoint &joint, const USDExportParameters &params, const std::vector<USDLink> &links, const std::string &plant_prim, const std::string &indent) {
    const USDLink &parent = links[joint.parent_link_index];
    const USDLink &child = links[joint.child_link_index];
    out << indent << "def PhysicsRevoluteJoint \"" << joint.name << "\" (\n";
    out << indent << "    prepend apiSchemas = [\"PhysxJointAPI\", \"PhysicsDriveAPI:angular\"]\n";
    out << indent << ")\n";
    out << indent << "{\n";

    std::string inner = indent + "    ";
    out << std::fixed << std::setprecision(6);
    out << inner << "rel physics:body0 = </" << plant_prim << "/Links/" << parent.name << ">\n";
    out << inner << "rel physics:body1 = </" << plant_prim << "/Links/" << child.name << ">\n";
    out << inner << "point3f physics:localPos0 = (" << joint.local_pos_parent.x << ", " << joint.local_pos_parent.y << ", " << joint.local_pos_parent.z << ")\n";
    out << inner << "point3f physics:localPos1 = (" << joint.local_pos_child.x << ", " << joint.local_pos_child.y << ", " << joint.local_pos_child.z << ")\n";
    // The joint frame is that of the outer segment, seen from the inner one through the inverse of local_rot1
    out << inner << "quatf physics:localRot0 = (" << joint.local_rot1_w << ", " << -joint.local_rot1_x << ", " << -joint.local_rot1_y << ", " << -joint.local_rot1_z << ")\n";
    out << inner << "quatf physics:localRot1 = (1, 0, 0, 0)\n";
    out << inner << "uniform token physics:axis = \"Y\"\n";
    out << inner << "bool physics:collisionEnabled = false\n";
    out << inner << "float physics:lowerLimit = -60\n";
    out << inner << "float physics:upperLimit = 60\n";

    const float rad_per_deg = PI_F / 180.f;
    out << std::defaultfloat << std::setprecision(9);
    out << inner << "float physxJoint:armature = " << joint.armature << "\n";
    if (params.max_joint_velocity > 0.f) {
        out << inner << "float physxJoint:maxJointVelocity = " << params.max_joint_velocity << "\n";
    }
    out << inner << "uniform token drive:angular:physics:type = \"force\"\n";
    out << inner << "float drive:angular:physics:stiffness = " << joint.stiffness * rad_per_deg << "\n";
    out << inner << "float drive:angular:physics:damping = " << joint.damping * rad_per_deg << "\n";
    out << inner << "float drive:angular:physics:targetPosition = " << joint.spring_preload.y / (joint.stiffness * rad_per_deg) << "\n";
    out << std::fixed << std::setprecision(6);

    out << indent << "}\n";
}

} // anonymous namespace

void PlantArchitecture::writePlantStructureUSD(uint plantID, const std::string &filename, const USDExportParameters &params) const {

    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::writePlantStructureUSD): Plant ID " + std::to_string(plantID) + " does not exist.");
    }

    const auto &plant = plant_instances.at(plantID);

    if (plant.shoot_tree.empty()) {
        helios_runtime_error("ERROR (PlantArchitecture::writePlantStructureUSD): Plant has no shoots to export.");
    }

    std::string output_file = filename;
    if (!validateOutputPath(output_file, {".usda", ".USDA"})) {
        helios_runtime_error("ERROR (PlantArchitecture::writePlantStructureUSD): Could not open file " + filename + " for writing. Make sure the directory exists and is writable.");
    } else if (getFileName(output_file).empty()) {
        helios_runtime_error("ERROR (PlantArchitecture::writePlantStructureUSD): The output file given was a directory. This argument should be the path to a file.");
    }

    ArticulationData artic = buildArticulationData(plant, params, context_ptr, *this);

    if (artic.links.empty()) {
        helios_runtime_error("ERROR (PlantArchitecture::writePlantStructureUSD): No valid segments found in plant. All segments may be shorter than min_segment_length.");
    }
    if (printmessages && artic.undivided_leaf_count > 0) {
        std::cerr << "WARNING (PlantArchitecture::writePlantStructureUSD): " << artic.undivided_leaf_count << " leaves were kept in one piece, because only leaves built by the default leaf prototype can be divided into segments." << std::endl;
    }
    checkUSDTextureFilesExist(artic.materials, "writePlantStructureUSD");

    std::ofstream out(output_file);
    if (!out.is_open()) {
        helios_runtime_error("ERROR (PlantArchitecture::writePlantStructureUSD): Could not open file " + output_file + " for writing.");
    }

    std::string plant_prim = sanitizePrimName("Plant_" + std::to_string(plantID));

    writeUSDAHeader(out, plant_prim);
    writePhysicsScene(out, params);

    out << "def Xform \"" << plant_prim << "\" (\n";
    out << "    prepend apiSchemas = [\"PhysicsArticulationRootAPI\", \"PhysxArticulationAPI\"]\n";
    out << ")\n";
    out << "{\n";
    out << "    bool physxArticulation:enabledSelfCollisions = false\n";
    out << "    int physxArticulation:solverPositionIterationCount = " << params.solver_position_iterations << "\n";
    out << "\n";

    // Nest PhysicsMaterials and Materials inside the default prim so referencing it is self-contained
    writePhysicsMaterial(out, params, "    ");
    writeVisualMaterials(out, artic.materials, getFilePath(output_file), plant_prim, "    ");

    out << "    def Xform \"Links\"\n";
    out << "    {\n";
    for (const auto &link : artic.links) {
        writeLinkPrim(out, link, artic.materials, params, plant_prim, "        ");
        out << "\n";
    }
    out << "    }\n";
    out << "\n";

    out << "    def Xform \"Joints\"\n";
    out << "    {\n";
    for (const auto &joint : artic.joints) {
        if (joint.is_fixed) {
            writeFixedJoint(out, joint, artic.links, plant_prim, "        ");
        } else if (joint.is_hinge) {
            writeHingeJoint(out, joint, params, artic.links, plant_prim, "        ");
        } else {
            writeSprungJoint(out, joint, params, artic.links, plant_prim, "        ");
        }
        out << "\n";
    }
    out << "    }\n";

    out << "}\n";

    out.close();

    if (printmessages) {
        std::cout << "Wrote USD articulated plant to " << output_file << " (" << artic.links.size() << " links, " << artic.joints.size() << " joints)" << std::endl;
    }
}

PlantArticulation PlantArchitecture::getPlantArticulation(uint plantID, const USDExportParameters &params) const {

    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::getPlantArticulation): Plant ID " + std::to_string(plantID) + " does not exist.");
    }

    const auto &plant = plant_instances.at(plantID);

    if (plant.shoot_tree.empty()) {
        helios_runtime_error("ERROR (PlantArchitecture::getPlantArticulation): Plant " + std::to_string(plantID) + " has no shoots.");
    }

    ArticulationData artic = buildArticulationData(plant, params, context_ptr, *this);

    if (artic.links.empty()) {
        helios_runtime_error("ERROR (PlantArchitecture::getPlantArticulation): No valid segments found in plant " + std::to_string(plantID) + ". All segments may be shorter than min_segment_length.");
    }

    if (printmessages && artic.undivided_leaf_count > 0) {
        std::cerr << "WARNING (PlantArchitecture::getPlantArticulation): " << artic.undivided_leaf_count << " leaves were kept in one piece, because only leaves built by the default leaf prototype can be divided into segments." << std::endl;
    }

    PlantArticulation articulation;
    articulation.links.reserve(artic.links.size());
    for (size_t i = 0; i < artic.links.size(); i++) {
        const USDLink &usd_link = artic.links[i];
        if (usd_link.parent_link_index >= static_cast<int>(i)) {
            helios_runtime_error("ERROR (PlantArchitecture::getPlantArticulation): Link " + usd_link.name + " precedes its parent link, which the articulation ordering does not allow.");
        }
        PlantArticulationLink link;
        link.name = usd_link.name;
        link.type = usd_link.organ_type;
        link.parent_index = usd_link.parent_link_index;
        link.position = usd_link.position;
        link.qw = usd_link.qw;
        link.qx = usd_link.qx;
        link.qy = usd_link.qy;
        link.qz = usd_link.qz;
        link.radius = usd_link.radius;
        link.half_length = usd_link.half_length;
        link.mass = usd_link.mass;
        link.inertia_diagonal = usd_link.inertia_diagonal;
        link.source_objID = usd_link.source_objID;
        link.joint = usd_link.joint;
        link.leaf_segment = usd_link.leaf_segment;
        link.leaf_segment_count = usd_link.leaf_segment_count;
        link.segment_vertices = usd_link.segment_vertices;
        if (usd_link.leaf_segment_count > 1) {
            link.segment_triangles = usd_link.mesh_vertices;
        }
        articulation.links.push_back(link);
    }

    for (const USDJoint &usd_joint: artic.joints) {
        if (usd_joint.is_fixed) {
            continue; // the root link is fixed to the world, which needs no joint
        }
        PlantArticulationJoint joint;
        joint.parent_index = usd_joint.parent_link_index;
        joint.child_index = usd_joint.child_link_index;
        joint.anchor_in_parent = usd_joint.local_pos_parent;
        joint.anchor_in_child = usd_joint.local_pos_child;
        joint.stiffness = usd_joint.stiffness;
        joint.damping = usd_joint.damping;
        joint.armature = usd_joint.armature;
        joint.is_hinge = usd_joint.is_hinge;
        if (usd_joint.is_hinge) {
            joint.hinge_axis = make_vec3(0, 1, 0);
        }
        joint.spring_preload = usd_joint.spring_preload;
        articulation.joints.push_back(joint);
    }

    return articulation;
}

// ============================================================================
// Growth Animation USD Export
// ============================================================================

void PlantArchitecture::registerGrowthFrame(uint plantID, float min_segment_length) {

    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::registerGrowthFrame): Plant ID " + std::to_string(plantID) + " does not exist.");
    }

    const auto &plant = plant_instances.at(plantID);

    if (plant.shoot_tree.empty()) {
        helios_runtime_error("ERROR (PlantArchitecture::registerGrowthFrame): Plant has no shoots to capture.");
    }

    USDExportParameters params;
    params.min_segment_length = min_segment_length;

    auto frame = std::make_shared<GrowthFrameSnapshot>();
    frame->time = plant.current_age;
    frame->artic_data = buildArticulationData(plant, params, context_ptr, *this);

    growth_animation_storage.plant_frames[plantID].push_back(std::move(frame));

    if (printmessages) {
        std::cout << "Registered growth frame " << growth_animation_storage.plant_frames[plantID].size()
                  << " for plant " << plantID << " (age=" << plant.current_age << " days, "
                  << growth_animation_storage.plant_frames[plantID].back()->artic_data.links.size() << " links)" << std::endl;
    }
}

void PlantArchitecture::clearGrowthFrames(uint plantID) {
    growth_animation_storage.plant_frames.erase(plantID);
}

uint PlantArchitecture::getGrowthFrameCount(uint plantID) const {
    auto it = growth_animation_storage.plant_frames.find(plantID);
    if (it == growth_animation_storage.plant_frames.end()) {
        return 0;
    }
    return it->second.size();
}

void PlantArchitecture::writePlantGrowthUSD(uint plantID, const std::string &filename, float seconds_per_frame) const {

    if (plant_instances.find(plantID) == plant_instances.end()) {
        helios_runtime_error("ERROR (PlantArchitecture::writePlantGrowthUSD): Plant ID " + std::to_string(plantID) + " does not exist.");
    }

    auto frames_it = growth_animation_storage.plant_frames.find(plantID);
    if (frames_it == growth_animation_storage.plant_frames.end() || frames_it->second.empty()) {
        helios_runtime_error("ERROR (PlantArchitecture::writePlantGrowthUSD): No growth frames registered for plant " + std::to_string(plantID) + ". Call registerGrowthFrame() first.");
    }

    const auto &frames = frames_it->second;
    uint num_frames = frames.size();

    std::string output_file = filename;
    if (!validateOutputPath(output_file, {".usda", ".USDA"})) {
        helios_runtime_error("ERROR (PlantArchitecture::writePlantGrowthUSD): Could not open file " + filename + " for writing. Make sure the directory exists and is writable.");
    } else if (getFileName(output_file).empty()) {
        helios_runtime_error("ERROR (PlantArchitecture::writePlantGrowthUSD): The output file given was a directory. This argument should be the path to a file.");
    }

    // --- Build superset topology ---
    // Collect all unique link names across all frames, and for each link keep the data from the last frame it appears in (canonical data).
    std::vector<std::string> link_order;  // ordered list of unique link names
    std::map<std::string, USDLink> canonical_links;  // link name -> canonical mesh/material data
    std::map<std::string, int> canonical_material_index;  // link name -> material index in merged material list

    // Merged material list across all frames
    std::vector<USDMaterial> all_materials;
    std::map<std::string, int> material_merge_cache;  // key -> index in all_materials

    // For each frame, track which links are present and their transforms
    // link_presence[link_name][frame_idx] = true if link exists at that frame
    std::map<std::string, std::vector<bool>> link_presence;
    // link_transforms[link_name][frame_idx] = (position, quaternion)
    struct LinkTransform {
        vec3 position;
        float qw, qx, qy, qz;
    };
    std::map<std::string, std::vector<LinkTransform>> link_transforms;

    for (uint f = 0; f < num_frames; f++) {
        const auto &artic = frames[f]->artic_data;

        // Merge materials from this frame
        std::map<int, int> frame_to_merged_mat;  // frame-local material index -> merged index
        for (int m = 0; m < (int)artic.materials.size(); m++) {
            const auto &mat = artic.materials[m];
            std::string key = mat.texture_file + "|" + std::to_string(mat.color.r) + "," + std::to_string(mat.color.g) + "," + std::to_string(mat.color.b);
            auto cache_it = material_merge_cache.find(key);
            if (cache_it != material_merge_cache.end()) {
                frame_to_merged_mat[m] = cache_it->second;
            } else {
                int idx = (int)all_materials.size();
                all_materials.push_back(mat);
                // Ensure unique material name
                all_materials.back().name = sanitizePrimName("Mat_" + std::to_string(idx));
                material_merge_cache[key] = idx;
                frame_to_merged_mat[m] = idx;
            }
        }

        for (const auto &link : artic.links) {
            // Initialize presence/transform vectors if first time seeing this link
            if (link_presence.find(link.name) == link_presence.end()) {
                link_order.push_back(link.name);
                link_presence[link.name].resize(num_frames, false);
                link_transforms[link.name].resize(num_frames);
            }

            link_presence[link.name][f] = true;
            link_transforms[link.name][f] = {link.position, link.qw, link.qx, link.qy, link.qz};

            // Update canonical data (last frame where link appears has most developed geometry)
            canonical_links[link.name] = link;
            if (link.material_index >= 0) {
                canonical_material_index[link.name] = frame_to_merged_mat[link.material_index];
            } else {
                canonical_material_index[link.name] = -1;
            }
        }
    }

    checkUSDTextureFilesExist(all_materials, "writePlantGrowthUSD");

    // --- Write USDA file ---
    std::ofstream out(output_file);
    if (!out.is_open()) {
        helios_runtime_error("ERROR (PlantArchitecture::writePlantGrowthUSD): Could not open file " + output_file + " for writing.");
    }

    out << std::fixed;

    std::string plant_prim = sanitizePrimName("Plant_" + std::to_string(plantID));

    // Blender maps USD time codes 1:1 to Blender frames and uses framesPerSecond for playback.
    // To make each growth frame last `seconds_per_frame` seconds, we space time codes by
    // fps * seconds_per_frame. E.g., 6 frames at 1 sec/frame with 24fps ->
    // time codes 0, 24, 48, 72, 96, 120 -> 5 seconds of animation at 24fps playback.
    float fps = 24.0f;
    float time_code_spacing = fps * seconds_per_frame;
    std::vector<float> time_codes(num_frames);
    for (uint f = 0; f < num_frames; f++) {
        time_codes[f] = f * time_code_spacing;
    }

    // Header
    out << "#usda 1.0\n";
    out << "(\n";
    out << "    defaultPrim = \"" << plant_prim << "\"\n";
    out << "    metersPerUnit = 1.0\n";
    out << "    upAxis = \"Z\"\n";
    out << "    startTimeCode = 0\n";
    out << "    endTimeCode = " << time_codes.back() << "\n";
    out << "    framesPerSecond = " << fps << "\n";
    out << "    timeCodesPerSecond = " << fps << "\n";
    out << ")\n\n";

    // Plant root Xform (Materials nested inside so referencing the default prim is self-contained)
    out << "def Xform \"" << plant_prim << "\"\n";
    out << "{\n";

    if (!all_materials.empty()) {
        writeVisualMaterials(out, all_materials, getFilePath(output_file), plant_prim, "    ");
    }

    // Write each link as a time-sampled Xform
    for (const auto &link_name : link_order) {
        const auto &presence = link_presence[link_name];
        const auto &transforms = link_transforms[link_name];
        const auto &canonical = canonical_links[link_name];
        int mat_idx = canonical_material_index[link_name];

        // Find the first frame where this link appears — used as the default position
        // for frames before the link exists, so geometry doesn't cluster at the origin.
        LinkTransform first_known = {canonical.position, canonical.qw, canonical.qx, canonical.qy, canonical.qz};
        for (uint f = 0; f < num_frames; f++) {
            if (presence[f]) {
                first_known = transforms[f];
                break;
            }
        }

        std::string prim_name = sanitizePrimName(link_name);

        out << "    def Xform \"" << prim_name << "\"\n";
        out << "    {\n";

        // For each transform property, we use "step" keyframing: before each growth frame's
        // time code, we insert a "hold" keyframe 1 Blender frame earlier with the previous
        // frame's value. This prevents Blender from smoothly interpolating between growth
        // frames — all transitions are instantaneous.

        // Time-sampled translate
        out << "        float3 xformOp:translate.timeSamples = {\n";
        {
            bool first_entry = true;
            for (uint f = 0; f < num_frames; f++) {
                const auto &t = presence[f] ? transforms[f] : first_known;

                // Hold keyframe: 1 Blender frame before this time code, hold the previous value
                if (f > 0 && time_codes[f] > 0) {
                    const auto &prev_t = presence[f - 1] ? transforms[f - 1] : first_known;
                    if (!first_entry) out << ",\n";
                    out << "            " << (time_codes[f] - 1.0f) << ": (" << prev_t.position.x << ", " << prev_t.position.y << ", " << prev_t.position.z << ")";
                    first_entry = false;
                }

                if (!first_entry) out << ",\n";
                out << "            " << time_codes[f] << ": (" << t.position.x << ", " << t.position.y << ", " << t.position.z << ")";
                first_entry = false;
            }
            out << "\n        }\n";
        }

        // Time-sampled orient
        out << "        quatf xformOp:orient.timeSamples = {\n";
        {
            bool first_entry = true;
            for (uint f = 0; f < num_frames; f++) {
                const auto &t = presence[f] ? transforms[f] : first_known;

                if (f > 0 && time_codes[f] > 0) {
                    const auto &prev_t = presence[f - 1] ? transforms[f - 1] : first_known;
                    if (!first_entry) out << ",\n";
                    out << "            " << (time_codes[f] - 1.0f) << ": (" << prev_t.qw << ", " << prev_t.qx << ", " << prev_t.qy << ", " << prev_t.qz << ")";
                    first_entry = false;
                }

                if (!first_entry) out << ",\n";
                out << "            " << time_codes[f] << ": (" << t.qw << ", " << t.qx << ", " << t.qy << ", " << t.qz << ")";
                first_entry = false;
            }
            out << "\n        }\n";
        }

        // Time-sampled scale: (0,0,0) hides organs before they appear, (1,1,1) shows them.
        out << "        float3 xformOp:scale.timeSamples = {\n";
        {
            bool first_entry = true;
            for (uint f = 0; f < num_frames; f++) {
                bool is_visible = presence[f];
                bool was_visible = (f > 0) && presence[f - 1];

                // Hold previous scale 1 frame before transition
                if (f > 0 && time_codes[f] > 0) {
                    if (!first_entry) out << ",\n";
                    out << "            " << (time_codes[f] - 1.0f) << ": " << (was_visible ? "(1, 1, 1)" : "(0, 0, 0)");
                    first_entry = false;
                }

                if (!first_entry) out << ",\n";
                out << "            " << time_codes[f] << ": " << (is_visible ? "(1, 1, 1)" : "(0, 0, 0)");
                first_entry = false;
            }
            out << "\n        }\n";
        }

        out << "        uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:orient\", \"xformOp:scale\"]\n";

        // Time-sampled visibility (kept for USD-compliant readers; scale-to-zero handles Blender)
        out << "        token visibility.timeSamples = {\n";
        for (uint f = 0; f < num_frames; f++) {
            out << "            " << time_codes[f] << ": \"" << (presence[f] ? "inherited" : "invisible") << "\"";
            out << (f < num_frames - 1 ? ",\n" : "\n");
        }
        out << "        }\n";

        // Static mesh from canonical frame
        bool has_mesh = false;
        if (canonical.link_type == USD_LINK_MESH && !canonical.mesh_vertices.empty()) {
            has_mesh = true;
        } else if (canonical.link_type == USD_LINK_CAPSULE && !canonical.mesh_vertices.empty()) {
            has_mesh = true;
        }

        // Helper: write visibility time samples on the child visual prim too, since Blender's
        // USD importer may not respect visibility inheritance from parent Xform.
        auto writeChildVisibility = [&]() {
            out << "            token visibility.timeSamples = {\n";
            for (uint f2 = 0; f2 < num_frames; f2++) {
                out << "                " << time_codes[f2] << ": \"" << (presence[f2] ? "inherited" : "invisible") << "\"";
                out << (f2 < num_frames - 1 ? ",\n" : "\n");
            }
            out << "            }\n";
        };

        if (has_mesh) {
            out << "\n";
            out << "        def Mesh \"Visual\" (\n";
            out << "            prepend apiSchemas = [\"MaterialBindingAPI\"]\n";
            out << "        )\n";
            out << "        {\n";

            writeChildVisibility();
            out << "            uniform token subdivisionScheme = \"none\"\n";
            out << "            bool doubleSided = 1\n";

            // Vertices
            out << "            point3f[] points = [";
            for (size_t v = 0; v < canonical.mesh_vertices.size(); v++) {
                if (v > 0) out << ", ";
                out << "(" << canonical.mesh_vertices[v].x << ", " << canonical.mesh_vertices[v].y << ", " << canonical.mesh_vertices[v].z << ")";
            }
            out << "]\n";

            // Extent
            if (!canonical.mesh_vertices.empty()) {
                float xmn = canonical.mesh_vertices[0].x, xmx = xmn;
                float ymn = canonical.mesh_vertices[0].y, ymx = ymn;
                float zmn = canonical.mesh_vertices[0].z, zmx = zmn;
                for (const auto &v : canonical.mesh_vertices) {
                    xmn = std::min(xmn, v.x); xmx = std::max(xmx, v.x);
                    ymn = std::min(ymn, v.y); ymx = std::max(ymx, v.y);
                    zmn = std::min(zmn, v.z); zmx = std::max(zmx, v.z);
                }
                out << "            float3[] extent = [(" << xmn << ", " << ymn << ", " << zmn
                    << "), (" << xmx << ", " << ymx << ", " << zmx << ")]\n";
            }

            // Face vertex counts
            out << "            int[] faceVertexCounts = [";
            for (size_t i = 0; i < canonical.mesh_face_vertex_counts.size(); i++) {
                if (i > 0) out << ", ";
                out << canonical.mesh_face_vertex_counts[i];
            }
            out << "]\n";

            // Face vertex indices
            out << "            int[] faceVertexIndices = [";
            for (size_t i = 0; i < canonical.mesh_face_vertex_indices.size(); i++) {
                if (i > 0) out << ", ";
                out << canonical.mesh_face_vertex_indices[i];
            }
            out << "]\n";

            // Normals — indexed faceVarying
            {
                std::vector<vec3> normals = computeFaceVaryingNormals(canonical.mesh_vertices, canonical.mesh_face_vertex_counts, canonical.mesh_face_vertex_indices);
                if (!normals.empty()) {
                    auto [unique_n, n_idx] = buildIndexedPrimvar(normals);
                    out << "            normal3f[] primvars:normals = [";
                    for (size_t i = 0; i < unique_n.size(); i++) {
                        if (i > 0) out << ", ";
                        out << "(" << unique_n[i].x << ", " << unique_n[i].y << ", " << unique_n[i].z << ")";
                    }
                    out << "] (\n                interpolation = \"faceVarying\"\n            )\n";
                    out << "            int[] primvars:normals:indices = [";
                    for (size_t i = 0; i < n_idx.size(); i++) { if (i > 0) out << ", "; out << n_idx[i]; }
                    out << "]\n";
                }
            }

            // UVs — indexed vertex
            if (!canonical.mesh_uvs.empty()) {
                auto [unique_uv, uv_idx] = buildIndexedPrimvarVec2(canonical.mesh_uvs);
                out << "            texCoord2f[] primvars:st = [";
                for (size_t i = 0; i < unique_uv.size(); i++) {
                    if (i > 0) out << ", ";
                    out << "(" << unique_uv[i].x << ", " << unique_uv[i].y << ")";
                }
                out << "] (\n                interpolation = \"vertex\"\n            )\n";
                out << "            int[] primvars:st:indices = [";
                for (size_t i = 0; i < uv_idx.size(); i++) { if (i > 0) out << ", "; out << uv_idx[i]; }
                out << "]\n";
            }

            // Material binding — path is now nested under the default prim
            if (mat_idx >= 0 && mat_idx < (int)all_materials.size()) {
                out << "            rel material:binding = </" << plant_prim << "/Materials/" << all_materials[mat_idx].name << ">\n";
            }

            out << "        }\n";
        } else if (canonical.link_type == USD_LINK_CAPSULE) {
            // Write a capsule shape for visual representation
            out << "\n";
            out << "        def Capsule \"Visual\"\n";
            out << "        {\n";
            writeChildVisibility();
            out << "            double radius = " << canonical.radius << "\n";
            out << "            double height = " << (2.0 * canonical.half_length) << "\n";
            out << "            uniform token axis = \"Z\"\n";
            if (mat_idx >= 0 && mat_idx < (int)all_materials.size()) {
                out << "            rel material:binding = </Materials/" << all_materials[mat_idx].name << ">\n";
            }
            out << "        }\n";
        }

        out << "    }\n\n";
    }

    out << "}\n";
    out.close();

    if (printmessages) {
        std::cout << "Wrote USD growth animation to " << output_file << " (" << link_order.size() << " prims, " << num_frames << " frames)" << std::endl;
    }
}
