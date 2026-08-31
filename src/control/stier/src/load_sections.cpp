#include "load_sections.h"


std::vector<Section> load_sections_from_yaml(const std::string& yaml_file) {
    std::vector<Section> sections;
    try {
        YAML::Node config = YAML::LoadFile(yaml_file);
        sections.clear();

        for (const auto& section : config["sections"]) {

            Section s;

            s.start_idx = section["start_idx"].as<int>();
            s.end_idx = section["end_idx"].as<int>();
            s.section_id = section["section_id"].as<int>();       
            s.target_vel = section["target_vel"].as<float>();


            sections.push_back(s);
            
            ROS_INFO("Loaded section: start=%d, end=%d, mid= %d, id=%d, vel=%f", 
                     s.start_idx, s.end_idx,s.mid_idx, s.section_id, s.target_vel);
        }

    } catch (const YAML::Exception& e) {
        ROS_ERROR("Failed to load YAML file: %s", e.what());
    }

    return sections;
}

