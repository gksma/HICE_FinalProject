#include <ros/ros.h>
#include <ros/package.h> 
#include <std_msgs/Int32.h> 
#include <yaml-cpp/yaml.h>
#include <vector>
#include <string>


struct Section {
    int start_idx;
    int end_idx;
    int section_id;
    int mid_idx;
    float target_vel;
};


std::vector<Section> sections;
int cur_idx = 0; 
std_msgs::Int32 section; 
float target_vel;
const float MAX_SPEED_PUREPURSUIT = 20.0f; 


// YAML 파일 로드
void load_sections_from_yaml(const std::string& yaml_file) {
    try {
        YAML::Node config = YAML::LoadFile(yaml_file);
        sections.clear();

        for (const auto& section : config["sections"]) {

            Section s;


            s.start_idx = section["start_idx"].as<int>();
            s.end_idx = section["end_idx"].as<int>();
            s.mid_idx = (s.start_idx + s.end_idx) / 2;
            s.section_id = section["section_id"].as<int>();       
            s.target_vel = section["target_vel"].as<float>();


            sections.push_back(s);
            
            ROS_INFO("Loaded section: start=%d, end=%d, mid= %d, id=%d, vel=%f", 
                     s.start_idx, s.end_idx,s.mid_idx, s.section_id, s.target_vel);
        }

    } catch (const YAML::Exception& e) {
        ROS_ERROR("Failed to load YAML file: %s", e.what());
    }
}


// * NOT YET *//
// * 이진 탐색 알고리즘 적용

void section_decide() {
    section.data = 99;
    int tail = 0;
    int head = sections.size();
    int flag;


    while(true)
    {
        flag = (tail + head)/2;
        Section s = sections[flag];

        if (cur_idx >= s.start_idx && cur_idx <= s.end_idx )
        {
            ROS_INFO("cur_idx: %d, %d - %d , section: %d, target_vel: %f", cur_idx,s.start_idx,s.end_idx,s.section_id, s.target_vel);
            section.data = s.section_id;
            return;
        }
        else if(cur_idx < s.mid_idx)
        {
            head = flag;
        }
        else // * cur_idx > s.mid_idx
        {
            tail = flag;
        }
    }
}


int main(int argc, char** argv) {
    // ROS 노드 초기화
    ros::init(argc, argv, "test_yaml");
    ros::NodeHandle nh;

    std::string yaml_file;
    if (!nh.getParam("sections_yaml_path", yaml_file)) {
        yaml_file = ros::package::getPath("stier") + "/sections/idx_std.yaml";
    }

    // YAML 파일 로드
    load_sections_from_yaml(yaml_file);



    // * TEST
    // 예시: cur_idx를 증가시키며 테스트
    ros::Rate rate(1); // 1Hz
    while (ros::ok()) {
        section_decide();
        cur_idx += 50; // 테스트용 증가, 실제로는 near_idx에서 설정
        if (cur_idx > 1000) cur_idx = 0; 
        ros::spinOnce();
        rate.sleep();
    }

    return 0;
}