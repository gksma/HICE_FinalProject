#include <ros/ros.h>
#include <ros/package.h> 
#include <std_msgs/Int32.h> 
#include <yaml-cpp/yaml.h>
#include <vector>
#include <string>

#define SECTION_FILE "/sections/idx_std.yaml"

struct Section 
{
    int start_idx;
    int end_idx;
    int section_id;
    float target_vel;
};



std::vector<Section> load_sections_from_yaml(const std::string& taml_file);