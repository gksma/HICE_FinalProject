//////////////
// INCLUDES //
//////////////

#include <iostream>
#include <sstream>
#include <fstream>
#include <string>
#include <cmath>
#include <ctime>
#include <chrono>
#include <iomanip>
#include <queue>
#include <algorithm>
#include <vector>
#include <fcntl.h>
#include <termios.h>
#include <unistd.h>
#include <sys/select.h>
#include <cerrno>

#include <ros/ros.h>
#include <ros/package.h>
#include <std_msgs/Int32.h>
#include <std_msgs/Float32.h>
#include <std_msgs/Bool.h>
#include <geometry_msgs/PoseStamped.h>
#include <ublox_msgs/NavPVT.h>
#include <erp42_msgs/DriveCmd.h>
#include <erp42_msgs/ModeCmd.h>
#include <erp42_msgs/SerialFeedBack.h>

#include "rddf.h"

/////////////
// DEFINES //
/////////////

#define PI_ 3.141592653f
#define CONTROL_FREQUENCY 16.0f
#define CONTROL_PERIOD (1.0f/CONTROL_FREQUENCY)

#define DEFAULT_SPEED 5.0f
#define DEFAULT_LD 1.0f
#define DEFAULT_RDDF "rddf_bb-01.txt"

// ---- Thermal / Firefighting params (기본값, rosparam으로 덮어쓰기 가능) ----
#define FIRE_TEMP_THRESHOLD_DEFAULT 40.0f   // 60℃ -> 30
#define FIRE_AREA_RATIO_DEFAULT     0.078f   // 40% -> 20% -> 4%
#define FIRE_CENTER_TOL_DEFAULT     0.7f    // 중심 정렬 허용 오차(그리드 index)
#define FIRE_SERIAL_DEV_DEFAULT     "/dev/ttyACM0"
#define FIRE_SERIAL_BAUD            B115200
#define FIRE_P_GAIN_DEFAULT         12.0f   // 열화상 수평 오프셋 → 조향 P이득(도/그리드idx)
#define FIRE_APPROACH_SPEED_DEFAULT 5       // 중앙 맞추는 동안 속도(kph)
#define FIRE_STRAIGHT_SPEED_DEFAULT 3       // 중앙 들어온 뒤 직진 속도(kph)
#define FIRE_SUPPRESS_HOLD_S_DEFAULT 10.0f  // 소화 명령 유지 시간(s)

// 열화상 수신 타임아웃(초) → 오래 안 들어오면 감지 해제
#define FIRE_STREAM_TIMEOUT_S       1.0f

/////////////////////
// NAMESPACE SETUP //
/////////////////////

using namespace std;

///////////////////////
// ENUMS AND STRUCTS //
///////////////////////

enum SectionType {
    STOP = 0,
    GPS_NAVIGATION = 1,
    LANE_FOLLOWING = 2,
    LIDAR_ONLY = 3,
    FIREFIGHTING = 4,   // ★ 추가
    TEST_STEERING = 99
};

struct CarState {
    // spec
    float wheelbase;
    float wheel_radius;
    float gps_to_rear;
    // position
    double x;
    double y;
    float heading;
    double last_position_update_time;
    // other states
    float speed;
    int idx_current;
    // cmd
    int cmd_steer;
    int cmd_speed;
    // feedback
    int feedback_steer;
    int feedback_speed;
    // gps
    float gps_speed;
};

struct PurePursuitConfig {
    float lookahead;
    float speed;
};

struct DriveCmd {
    int steer;
    int speed;
};

//////////////////////
// GLOBAL VARIABLES //
//////////////////////

CarState car;
Rddf rddf;
PurePursuitConfig config;
DriveCmd vision_cmd;
DriveCmd lidar_cmd;

double target_x_log;
double target_y_log;

///////////////////////
// LOGGING FUNCTIONS //
///////////////////////

string getPathOfLogFile() {
    string ROS_HOME = ros::package::getPath("stier");
    time_t now = time(0);
    tm *ltm = localtime(&now);
    stringstream ss;
    ss << ROS_HOME << "/log/"
       << setw(2) << setfill('0') << 1 + ltm->tm_mon
       << setw(2) << setfill('0') << ltm->tm_mday << "_"
       << setw(2) << setfill('0') << ltm->tm_hour
       << setw(2) << setfill('0') << ltm->tm_min << ".txt";
    return ss.str();
}

ofstream log_file(getPathOfLogFile());

void startLogging() {
    if (!log_file) {
        ROS_WARN("Faile To Write Log File!");
    }
    log_file << "no." << "\t";
    log_file << "car.x" << "\t";
    log_file << "car.y" << "\t";
    log_file << "car.heading" << "\t";
    log_file << "car.cmd_steer" << "\t";
    log_file << "car.feedback_steer" << "\t";
    log_file << "target_x" << "\t";
    log_file << "target_y" << "\t";
    log_file << endl;
    log_file.precision(12);
}

void updateLogging() {
    static int num = 0;
    log_file << num << "\t";
    log_file << car.x << "\t";
    log_file << car.y << "\t";
    log_file << car.heading << "\t";
    log_file << car.cmd_steer << "\t";
    log_file << car.feedback_steer << "\t";
    log_file << target_x_log << "\t";
    log_file << target_y_log << "\t";
    log_file << endl;
    num++;
}

void finishLogging() {
    log_file.close();
}

///////////////////////
// CONTROL FUNCTIONS //
///////////////////////

void calculate_lookahead_point_position(double* x_target, double* y_target, double x, double y) {
    int idx = rddf.calculateNearestIdx(x, y);
    int idx_max = rddf.getMaxIdx();
    float lookahead = config.lookahead;
    float lookahead_pow = std::pow(lookahead, 2);
    while (idx <= idx_max) {
        double x_p = rddf.getX(idx);
        double y_p = rddf.getY(idx);
        if (idx == idx_max) {
            (*x_target) = x_p;
            (*y_target) = y_p;
            return;
        }
        double dx = x_p - x;
        double dy = y_p - y;
        float dist_pow = std::pow(dx, 2) + std::pow(dy, 2);
        if (dist_pow < lookahead_pow) {
            idx ++;
        } else {
            break;
        }
    }
    if (idx == 0) {
        (*x_target) = rddf.getX(0);
        (*y_target) = rddf.getY(0);
        return;
    }
    int idx_1 = std::max(idx-1, 0);
    double x_p1 = rddf.getX(idx_1);
    double y_p1 = rddf.getY(idx_1);
    double dx_p1 = x_p1 - x;
    double dy_p1 = y_p1 - y;
    float dist_1 = std::sqrt(std::pow(dx_p1, 2)+std::pow(dy_p1, 2));

    int idx_2 = idx;
    double x_p2 = rddf.getX(idx_2);
    double y_p2 = rddf.getY(idx_2);
    double dx_p2 = x_p2 - x;
    double dy_p2 = y_p2 - y;
    float dist_2 = std::sqrt(std::pow(dx_p2, 2)+std::pow(dy_p2, 2));

    double dx_p = dx_p2 - dx_p1;
    double dy_p = dy_p2 - dy_p1;
    double dist_point_pow = std::pow(dx_p, 2)+std::pow(dy_p, 2);
    double dot_product_point = dx_p1 * dx_p + dy_p1 * dy_p;
    double a = dist_point_pow;
    double b = 2.0 * dot_product_point;
    double c = std::pow(dist_1, 2)-lookahead_pow;
    double discriminant = b*b - 4.0 * a * c;
    if (discriminant < 0) {
        std::cerr << "오류: 판별식이 음수입니다. (해가 없음)" << std::endl;
        (*x_target) = x_p1;
        (*y_target) = y_p1;
        return;
    }
    double t1 = (-b + std::sqrt(discriminant)) / (2.0 * a);
    double t2 = (-b - std::sqrt(discriminant)) / (2.0 * a);
    double t;
    if(t1 >= 0.0 && t1 <= 1.0)
        t = t1;
    else if(t2 >= 0.0 && t2 <= 1.0)
        t = t2;
    else {
        std::cerr << "오류: [0,1] 구간 내의 유효한 t값이 없습니다." << std::endl;
        (*x_target) = x_p1;
        (*y_target) = y_p1;
        return;
    }
    (*x_target) = x_p1 + t * dx_p;
    (*y_target) = y_p1 + t * dy_p;
    target_x_log = (*x_target);
    target_y_log = (*y_target);
    return;
}

float calculate_steer_using_pure_pursuit(double x, double y, float heading) {
    double current_x = car.x;
    double current_y = car.y;

    // 타겟 포인트
    double x_target;
    double y_target;
    calculate_lookahead_point_position(&x_target, &y_target, x, y);
    float dis = std::sqrt(std::pow(x_target - current_x, 2)+std::pow(y_target - current_y, 2));

    double dx = x_target - current_x;
    double dy = y_target - current_y;
    float alpha = ((float(atan2(dx,dy))));
    float cog = car.heading;
    float temp_alpha = (alpha - cog);
    if (cog > PI_ && cog <= 2 * PI_) temp_alpha += 2 * PI_;
    static float wheelbase = 0.73;
    float current_steer;
    current_steer = atan2f(2.0f * wheelbase * sinf(temp_alpha) / (dis), 1.0f);
    current_steer = current_steer * 180.0f / PI_;
    current_steer = std::clamp(current_steer, -25.0f, 25.0f);
    return current_steer;
}

//////////////////////////////
// Thermal / Fire subsystem //
//////////////////////////////

struct ThermalFrame {
    // 8x8
    float v[8][8];
    bool valid = false;
    ros::Time stamp;
};

static int g_fire_fd = -1;
static std::string g_fire_buf;
static float g_fire_temp_thr = FIRE_TEMP_THRESHOLD_DEFAULT;
static float g_fire_area_ratio_thr = FIRE_AREA_RATIO_DEFAULT;
static float g_fire_center_tol = FIRE_CENTER_TOL_DEFAULT;
static float g_fire_P_gain = FIRE_P_GAIN_DEFAULT;
static int   g_fire_approach_speed = FIRE_APPROACH_SPEED_DEFAULT;
static int   g_fire_straight_speed = FIRE_STRAIGHT_SPEED_DEFAULT;
static double g_fire_suppress_hold_s = FIRE_SUPPRESS_HOLD_S_DEFAULT;
static std::string g_fire_serial_dev = FIRE_SERIAL_DEV_DEFAULT;

static ros::Publisher g_pub_suppress; // /suppress_fire Bool

// 시리얼 오픈
static int openSerialFire(const std::string& dev, speed_t baud)
{
    int fd = open(dev.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
    if (fd < 0) { perror("open"); return -1; }

    termios tio{};
    if (tcgetattr(fd, &tio) != 0) { perror("tcgetattr"); close(fd); return -1; }

    cfmakeraw(&tio);
    cfsetispeed(&tio, baud);
    cfsetospeed(&tio, baud);

    tio.c_cflag &= ~PARENB;
    tio.c_cflag &= ~CSTOPB;
    tio.c_cflag &= ~CSIZE;
    tio.c_cflag |= CS8;
    tio.c_cflag &= ~CRTSCTS;
    tio.c_cflag |= (CLOCAL | CREAD);

    tio.c_cc[VMIN]  = 0;
    tio.c_cc[VTIME] = 1;

    if (tcsetattr(fd, TCSANOW, &tio) != 0) { perror("tcsetattr"); close(fd); return -1; }

    usleep(2000 * 1000); // 아두이노 리셋 대기
    return fd;
}

static inline void trimCRLF(std::string& s) {
    while (!s.empty() && (s.back()=='\n' || s.back()=='\r')) s.pop_back();
}

// "v1,...,v64" → ThermalFrame
static bool parseThermalLine(const std::string& line, ThermalFrame& tf)
{
    std::vector<float> vals; vals.reserve(64);
    std::string tmp; std::stringstream ss(line);
    while (std::getline(ss, tmp, ',')) 
    {
        if (tmp.empty()) return false;
        char* endp = nullptr;
        float v = strtof(tmp.c_str(), &endp);
        if (endp == tmp.c_str()) return false;
        vals.push_back(v);
    }
    if (vals.size() != 64) return false;
    int k=0;
    for (int r=0; r<8; ++r)
    {
        for (int c=0; c<8; ++c)
        {
            tf.v[r][c] = vals[k++];
        }
    }      
    tf.valid = true;
    tf.stamp = ros::Time::now();
    return true;
}

// 논블로킹 수신 → 최신 프레임 채워줌
static ThermalFrame pollThermal()
{
    ThermalFrame tf{};
    if (g_fire_fd < 0) return tf;

    fd_set rfds;
    FD_ZERO(&rfds); FD_SET(g_fire_fd, &rfds);
    timeval tv{0, 0};
    int ret = select(g_fire_fd+1, &rfds, nullptr, nullptr, &tv);
    if (ret < 0 && errno != EINTR) {
        perror("select");
        return tf;
    }
    if (ret > 0 && FD_ISSET(g_fire_fd, &rfds)) {
        char tmp[512];
        ssize_t n = read(g_fire_fd, tmp, sizeof(tmp));
        if (n > 0) g_fire_buf.append(tmp, tmp + n);
    }

    // 줄 단위
    size_t pos=0;
    ThermalFrame latest{};
    bool found=false;
    while (true) {
        size_t nl = g_fire_buf.find('\n', pos);
        if (nl == std::string::npos) { g_fire_buf.erase(0, pos); break; }
        std::string line = g_fire_buf.substr(pos, nl - pos + 1);
        pos = nl + 1;
        trimCRLF(line);
        if (line.empty()) continue;
        ThermalFrame tmpf;
        if (parseThermalLine(line, tmpf)) { latest = tmpf; found=true; }
    }
    if (found) return latest;
    return tf;
}

// 화재 존재 유무, 화점 무게중심, 고온 픽셀 비율 계산
static void analyzeThermal(const ThermalFrame& tf, bool& fire_present,
                           float& cx, float& cy, float& area_ratio)
{
    fire_present = false;
    cx=0.0f; cy=0.0f; area_ratio=0.0f;
    if (!tf.valid)
    {
        ROS_WARN_THROTTLE(1.0, "Not Valid Sensor Value\n");
        return;
    }
    

    int hot_count=0;
    double sx=0, sy=0;

    std::ios::fmtflags old_flags = std::cout.flags();
    std::streamsize old_prec = std::cout.precision();

    std::cout << std::fixed << std::setprecision(3);
    for (int r=0; r<8; ++r) 
    {
        for (int c=0; c<8; ++c) 
        {
            double temp = tf.v[r][c];
            if (temp >= g_fire_temp_thr) 
            {
                std::cout << "\033[1;31m";  // 빨간색
                hot_count++;
                sx += c; sy += r;
            }

            else
            {
                std::cout << "\033[0m";     // 기본색
            }
            std::cout << std::setw(8) << temp;
        }
        std::cout << "\033[0m" << std::endl;
    }
    std::cout << std::endl;
    
    if (hot_count > 0) 
    {
        fire_present = true;
        cx = (float)(sx / hot_count);
        cy = (float)(sy / hot_count);
        area_ratio = (float)hot_count / 64.0f;
    }

    std::cout.flags(old_flags);
    std::cout.precision(old_prec);
}

// 중앙 정렬 여부
static bool isCentered(float cx, float cy)
{
    // 그리드 중심은 (3.5, 3.5)
    return (std::fabs(cx - 3.5f) <= g_fire_center_tol) &&
           (std::fabs(cy - 6.0f) <= g_fire_center_tol);
}

//////////////////////////////
// Firefighting 상태 기계   //
//////////////////////////////

enum FirefightPhase {
    FF_SEARCH = 0,    // GPS/RDDF 진행 중, 화재 탐지 대기
    FF_ALIGN = 1,     // 화점 중앙 정렬
    FF_STRAIGHT = 2,  // 정중앙 들어온 뒤 직진 유지
    FF_SUPPRESS = 3   // 소화 명령 발행(라치)
};

static FirefightPhase g_ff_phase = FF_SEARCH;
static ros::Time g_last_thermal_time(0);
static ros::Time g_suppress_start(0);
static bool g_suppressing = false;

///////////////////////////
// predict next position //
///////////////////////////

void update_position_with_prediction(double current_x, double current_y, float current_speed, 
    float current_heading, float current_steer, double dt) {

    const double wheelbase = car.wheelbase; 
    double v = current_speed * (1000.0f / 3600.0f);
    double steer_rad = current_steer * (PI_ / 180.0f) * 2;

    double new_x, new_y, new_heading;
    current_heading = PI_/2 - current_heading;
    if (fabs(steer_rad) < 1e-6) {
        new_x = current_x + v * dt * cos(current_heading);
        new_y = current_y + v * dt * sin(current_heading);
        new_heading = current_heading;
    } else {
        double R = wheelbase / tan(steer_rad);
        double omega = v / R;
        new_x = current_x + R * (sin(current_heading + omega * dt) - sin(current_heading));
        new_y = current_y - R * (cos(current_heading + omega * dt) - cos(current_heading));
        new_heading = PI_/2 - (current_heading) + omega * dt;
    }
    car.x = new_x;
    car.y = new_y;
    car.heading = new_heading;
    car.last_position_update_time = ros::Time::now().toSec();
}

////////////////////////
// CALLBACK FUNCTIONS //
////////////////////////
void callback_utm(const geometry_msgs::PoseStamped::ConstPtr& coordinate)
{
    car.x = coordinate->pose.position.x;
    car.y = coordinate->pose.position.y;
    car.last_position_update_time = ros::Time::now().toSec();
}

void callback_navpvt(const ublox_msgs::NavPVT::ConstPtr& msg)
{
    float cog = msg->heading * 1e-5;
    cog= cog * PI_ / 180.0;
    car.heading = cog;
    car.gps_speed = msg->gSpeed * 0.0036;
    car.last_position_update_time = ros::Time::now().toSec();
}

void serialFeedback(const erp42_msgs::SerialFeedBack::ConstPtr& feedback_msg){
    car.feedback_speed = feedback_msg->speed;
    car.feedback_steer = feedback_msg->steer;
    car.last_position_update_time = ros::Time::now().toSec();
}

void callback_insideDeg(const std_msgs::Float32::ConstPtr& msg)
{
    vision_cmd.steer = msg->data;
    vision_cmd.speed = 20;
}

void callback_isLaneDetect(const std_msgs::Bool::ConstPtr& msg)
{
    vision_cmd.speed = 15;
}

void missionKPHCallback(const std_msgs::Float32::ConstPtr& msgs){
    lidar_cmd.speed = static_cast<uint16_t>(msgs->data);
}

void missionDegCallback(const std_msgs::Float32::ConstPtr& msgs){
    lidar_cmd.steer = static_cast<uint16_t>(msgs->data);
}

//////////////////////
// Section decision //
//////////////////////

// 섹션 선택 로직: 화재 상태에 따라 FIREFIGHTING 진입/유지
SectionType get_section() {
    // 열화상 스트림 타임아웃: 일정 시간 데이터 없으면 FF 해제
    if (g_ff_phase != FF_SEARCH) {
        if ((ros::Time::now() - g_last_thermal_time).toSec() > FIRE_STREAM_TIMEOUT_S) {
            ROS_WARN_THROTTLE(1.0, "Thermal stream timeout -> back to SEARCH");
            g_ff_phase = FF_SEARCH;
            g_suppressing = false;
            std_msgs::Bool b; b.data = false;
            g_pub_suppress.publish(b);
        }
    }

    if (g_ff_phase == FF_SEARCH) 
    {
        // 기본 논리: GPS/차선/라이다 섹션 매핑(예제는 GPS 우선)
        int max_idx = rddf.getMaxIdx();
        if (car.idx_current >= max_idx) return SectionType::STOP;
        if (car.idx_current >= 21 && car.idx_current <= 54) return SectionType::LANE_FOLLOWING;

        return SectionType::GPS_NAVIGATION;
    } 
    else 
    {
        return SectionType::FIREFIGHTING;
    }
}

////////////////////////////
// Drive cmd computations //
////////////////////////////

// GPS 순항
erp42_msgs::DriveCmd update_drive_cmd_gps_navigation() {
    erp42_msgs::DriveCmd drive_cmd;
    // steer
    drive_cmd.Deg = calculate_steer_using_pure_pursuit(car.x, car.y, car.heading);

    // damping mode (거리/헤딩 조건으로 속도 제한)
    float distance_error = rddf.calculateDistancePowFromIdx(car.x, car.y, car.idx_current);
    static bool damping_mode = false;
    if (distance_error > 0.5) damping_mode = true;
    float desired_heading = rddf.calculateHeading(car.idx_current);
    bool is_heading_aligned = std::abs(desired_heading-car.heading) < PI_/24;
    if ((distance_error < 0.01) && is_heading_aligned) damping_mode = false;

    // speed
    static float speed = 10;
    static float speed_cmd = 10;
    speed_cmd = config.speed;
    if (damping_mode) speed_cmd = 10;

    static float speed_step = 1;
    static int idx_step = 1;
    static int idx_prev = 0;
    if (speed_cmd > speed) {
        if ((car.idx_current-idx_prev) >= idx_step) {
            speed = speed + speed_step;
            idx_prev = car.idx_current;
        }
    } else {
        speed = speed_cmd;
    }

    // soft stop
    int idx_remained = rddf.getMaxIdx() - car.idx_current;
    int speed_soft_stop = idx_remained * speed_step + 5;
    speed = std::min((int)speed, (int)speed_soft_stop);
    drive_cmd.KPH = speed;
    return drive_cmd;
}

// ★ FIREFIGHTING 제어
// 열화상 기반 조향/속도 + 소화 명령 발행
erp42_msgs::DriveCmd update_drive_cmd_firefighting(const ThermalFrame& tf)
{
    erp42_msgs::DriveCmd cmd; cmd.KPH = 0; cmd.Deg = 0;

    bool fire_present=false;
    float cx=0, cy=0, area_ratio=0;
    analyzeThermal(tf, fire_present, cx, cy, area_ratio);

    if (!fire_present) 
    { 
        g_ff_phase = FF_SEARCH; // Phase 0
        g_suppressing = false;
        std_msgs::Bool b; b.data = false;
        g_pub_suppress.publish(b);
        ROS_WARN_THROTTLE(1.0, "No fire present -> back to SEARCH");
        // 안전하게 정지 또는 저속
        cmd.KPH = 0;
        cmd.Deg = 0;
        return cmd;
    }

    if (g_ff_phase == FF_ALIGN) 
    { // Phase 1

        float ex = (cx - 3.5f); // [-3.5..+3.5]
        float steer_deg = g_fire_P_gain * ex; // 간단 P제어
        steer_deg = std::clamp(steer_deg, -25.0f, 25.0f);

        cmd.Deg = (int)std::round(steer_deg);
        cmd.KPH = g_fire_approach_speed;

        if (isCentered(cx, cy)) 
        {
            g_ff_phase = FF_STRAIGHT; // Phase 1 -> 2
            ROS_INFO("Fire centered: cx=%.2f, cy=%.2f -> STRAIGHT", cx, cy);
        }
    }

    else if (g_ff_phase == FF_STRAIGHT) 
    { // Phase 2
        // 정중앙이면 직진 유지(조향 0, 저속)
        cmd.Deg = 0;
        cmd.KPH = g_fire_straight_speed;
        ROS_INFO("%f", area_ratio);

        // 면적 조건 체크
        if (area_ratio >= g_fire_area_ratio_thr) 
        {
            g_ff_phase = FF_SUPPRESS; // Phase 2 -> 3
            g_suppressing = true;
            g_suppress_start = ros::Time::now();
            std_msgs::Bool b; b.data = true;
            g_pub_suppress.publish(b);
            const char* msg = "1\n";
            write(g_fire_fd, msg, strlen(msg));
            ROS_INFO("SUPPRESS START (area ratio=%.2f >= %.2f)", area_ratio, g_fire_area_ratio_thr);
        }

        // 중심에서 벗어나면 다시 ALIGN
        if (!isCentered(cx, cy)) 
        {
            g_ff_phase = FF_ALIGN; // Phase 2 -> 1
            ROS_INFO("Center lost -> ALIGN");
        }
    }

    else if (g_ff_phase == FF_SUPPRESS) 
    { // Phase 3
        // 소화 중: 직진 정지(혹은 아주 저속), 조향 0, 소화 신호 유지
        cmd.Deg = 0;
        cmd.KPH = 0;

        // 유지 시간 경과 시 소화 해제
        if ((ros::Time::now() - g_suppress_start).toSec() >= g_fire_suppress_hold_s) {
            g_suppressing = false;
            std_msgs::Bool b; b.data = false;
            g_pub_suppress.publish(b);
            ROS_INFO("SUPPRESS END (%.1fs)", g_fire_suppress_hold_s);

            // 소화 이후: 상황에 따라 재정렬/종료 로직 결정
            // 여기서는 화재가 계속 감지되면 다시 ALIGN, 아니면 종료
            if (area_ratio >= g_fire_area_ratio_thr) 
            {
                g_ff_phase = FF_ALIGN; // 조금 물러서서 재정렬하도록
            } 
            else 
            {
                g_ff_phase = FF_SEARCH;
            }
        }
    }
    else 
    { // FF_SEARCH에서 바로 호출될 일은 없음
        g_ff_phase = FF_ALIGN;
        cmd.KPH = g_fire_approach_speed;
    }

    return cmd;
}

///////////////////
// MAIN FUNCTION //
///////////////////

int main(int argc, char** argv)
{
    ros::init(argc, argv, "pp");
    ros::NodeHandle nh;
    ros::NodeHandle pnh("~");

    // ----- Subscribers -----
    ros::Subscriber sub = nh.subscribe("utm", 1, callback_utm);
    ros::Subscriber gps_sub = nh.subscribe("/ublox_position_receiver/navpvt", 1, callback_navpvt);
    ros::Subscriber feedback_sub = nh.subscribe("/erp42_serial/feedback", 1, serialFeedback);

    ros::Subscriber sub_insideDeg = nh.subscribe("insideDeg", 10, callback_insideDeg);
    ros::Subscriber sub_islanedetect = nh.subscribe("islanedetect", 10, callback_isLaneDetect);

    ros::Subscriber lidar_sub1 = nh.subscribe("/missionKPH", 1, missionKPHCallback);
    ros::Subscriber lidar_sub2 = nh.subscribe("/missionDeg", 1, missionDegCallback);

    // ----- Publishers -----
    ros::Publisher drive_pub = nh.advertise<erp42_msgs::DriveCmd>("/erp42_serial/drive", 1);
    ros::Publisher section_pub = nh.advertise<std_msgs::Int32>("/section", 1);
    ros::Publisher speed_pub = nh.advertise<std_msgs::Float32>("/gps_speed", 1); 
    ros::Publisher current_idx_pub = nh.advertise<std_msgs::Int32>("/current_idx", 1);
    g_pub_suppress = nh.advertise<std_msgs::Bool>("/suppress_fire", 1, true); // latch=true

    ros::Rate loop_rate(CONTROL_FREQUENCY);
    ROS_INFO("ros node started!");

    // ----- Car params -----
    car.wheelbase = 0.730;
    car.wheel_radius = 0.115;
    car.gps_to_rear = 0.565;
    car.last_position_update_time = ros::Time::now().toSec();

    int section_fix = 4;

    vision_cmd.steer = 0; vision_cmd.speed = 0;
    lidar_cmd.steer  = 0; lidar_cmd.speed  = 0;

    // ----- Load params -----
    ROS_INFO("loading parameters..");
    string rddf_name = pnh.param<string>("rddf", (string)DEFAULT_RDDF); 
    ROS_INFO("-- rddf : %s", rddf_name.c_str());

    config.lookahead = pnh.param("ld", (float)DEFAULT_LD);
    ROS_INFO("-- ld : %f", config.lookahead);

    config.speed = pnh.param("speed", (float)DEFAULT_SPEED);
    ROS_INFO("-- speed : %f", config.speed);

    section_fix = pnh.param("section_fix", -1);
    section_fix =4;
    if (section_fix != -1) ROS_WARN("-- using section_fix : %d", section_fix);

    // Fire params
    g_fire_temp_thr = pnh.param("fire_temp_threshold", (float)FIRE_TEMP_THRESHOLD_DEFAULT);
    g_fire_area_ratio_thr = pnh.param("fire_area_ratio", (float)FIRE_AREA_RATIO_DEFAULT);
    g_fire_center_tol = pnh.param("fire_center_tol", (float)FIRE_CENTER_TOL_DEFAULT);
    g_fire_P_gain = pnh.param("fire_p_gain", (float)FIRE_P_GAIN_DEFAULT);
    g_fire_approach_speed = pnh.param("fire_approach_speed", (int)FIRE_APPROACH_SPEED_DEFAULT);
    g_fire_straight_speed = pnh.param("fire_straight_speed", (int)FIRE_STRAIGHT_SPEED_DEFAULT);
    g_fire_suppress_hold_s = pnh.param("fire_suppress_hold_s", (double)FIRE_SUPPRESS_HOLD_S_DEFAULT);
    g_fire_serial_dev = pnh.param<string>("fire_serial_dev", (string)FIRE_SERIAL_DEV_DEFAULT);

    ROS_INFO("-- fire_temp_threshold : %.1f", g_fire_temp_thr);
    ROS_INFO("-- fire_area_ratio     : %.2f", g_fire_area_ratio_thr);
    ROS_INFO("-- fire_center_tol     : %.2f", g_fire_center_tol);
    ROS_INFO("-- fire_p_gain         : %.2f", g_fire_P_gain);
    ROS_INFO("-- fire_approach_speed : %d",   g_fire_approach_speed);
    ROS_INFO("-- fire_straight_speed : %d",   g_fire_straight_speed);
    ROS_INFO("-- fire_suppress_hold_s: %.1f", g_fire_suppress_hold_s);
    ROS_INFO("-- fire_serial_dev     : %s",   g_fire_serial_dev.c_str());

    // ----- RDDF load -----
    ROS_INFO("loading rddf..");
    string rddf_path = ros::package::getPath("stier") + "/paths/" + rddf_name;
    if(rddf.load(rddf_path) == 0) {
        ROS_INFO("-- rddf name : %s", rddf.getFilePath().c_str());
        ROS_INFO("-- rddf count : %d", rddf.getCount());
    } else {
        ROS_WARN("-- rddf loading failed");
        ros::shutdown();
        return 0;
    }
    
    // ----- Thermal serial open -----
    g_fire_fd = openSerialFire(g_fire_serial_dev, FIRE_SERIAL_BAUD);
    if (g_fire_fd < 0) {
        ROS_ERROR("Failed to open thermal serial. Firefighting disabled until connected.");
    } else {
        g_fire_buf.reserve(4096);
        ROS_INFO("Thermal serial opened: %s", g_fire_serial_dev.c_str());
    }

    // start logging
    startLogging();

    // ready countdown
    int countdown = 3;
    ROS_INFO("the car is ready! wait for %d seconds..", countdown);
    for ( int i=countdown; i>0; i--) {
        ROS_INFO("-- %d", i);
        ros::Duration(1.0).sleep();
    }
    
    ROS_INFO("control loop will start now!"); 
    ThermalFrame tf_last{};
    while (ros::ok()) {
        ros::spinOnce();

        // 최신 열화상 프레임 폴링
        ThermalFrame tf = pollThermal();
        if (tf.valid) {
            tf_last = tf;
            g_last_thermal_time = tf.stamp;
            // 화재 최초 감지시 상태 전환(SEARCH → ALIGN)
            bool fire_present=false; float cx=0, cy=0, area_ratio=0;
            analyzeThermal(tf, fire_present, cx, cy, area_ratio);
            if (g_ff_phase == FF_SEARCH && fire_present) {
                g_ff_phase = FF_ALIGN;
                
                ROS_WARN("FIRE DETECTED -> ALIGN (cx=%.2f, cy=%.2f, ratio=%.2f)", cx, cy, area_ratio);
            }
        }

        car.idx_current = rddf.calculateNearestIdx(car.x, car.y);

        SectionType section = get_section();
        if (section_fix != -1) {
            section = static_cast<SectionType>(section_fix);
        }
        
        erp42_msgs::DriveCmd drive_cmd;
        switch (section) {
            case SectionType::GPS_NAVIGATION:
                drive_cmd = update_drive_cmd_gps_navigation();
                ROS_INFO_THROTTLE(0.5, "GPS | x:%8.2f y:%8.2f idx:%d/%d KPH:%2d Deg:%3d",
                    car.x, car.y, car.idx_current, rddf.getMaxIdx(), drive_cmd.KPH, drive_cmd.Deg);
                break;

            case SectionType::LANE_FOLLOWING:
                drive_cmd.KPH = vision_cmd.speed;
                drive_cmd.Deg = vision_cmd.steer;
                ROS_INFO_THROTTLE(0.5, "LANE | KPH:%2d Deg:%3d", drive_cmd.KPH, drive_cmd.Deg);
                break;

            case SectionType::LIDAR_ONLY:
                drive_cmd.KPH = lidar_cmd.speed;
                drive_cmd.Deg = lidar_cmd.steer;
                ROS_INFO_THROTTLE(0.5, "LIDAR | KPH:%2d Deg:%3d", drive_cmd.KPH, drive_cmd.Deg);
                break;

            case SectionType::FIREFIGHTING:
            {
                // 마지막으로 받은 열화상 프레임 기준으로 제어
                drive_cmd = update_drive_cmd_firefighting(tf_last);
                ROS_INFO_THROTTLE(0.5, "FIRE | phase:%d KPH:%2d Deg:%3d suppress:%d",
                                  (int)g_ff_phase, drive_cmd.KPH, drive_cmd.Deg, (int)g_suppressing);
                // for (uint8_t i = 0; i < 8; i++)
                // {
                //     for (uint8_t j = 0; j < 8; j++)
                //     {
                //         double temp = tf_last.v[i][j];

                //         if (temp >= FIRE_TEMP_THRESHOLD_DEFAULT)
                //             std::cout << "\033[1;31m";  
                //         else
                //             std::cout << "\033[0m";     

                //         std::cout << std::fixed << std::setprecision(3) << temp << " ";
                //     }
                //     std::cout << "\033[0m" << std::endl;
                // }

                // std::cout << std::endl;


                break;
            }

            default:
                drive_cmd.KPH = 0;
                drive_cmd.Deg = 0;
                break;
        }

        // publish
        car.cmd_speed = drive_cmd.KPH;
        car.cmd_steer = drive_cmd.Deg;
        drive_pub.publish(drive_cmd);

        std_msgs::Int32 section_msg; section_msg.data = (int)section;
        section_pub.publish(section_msg);

        std_msgs::Float32 speed_msg; speed_msg.data = car.gps_speed;
        speed_pub.publish(speed_msg);

        std_msgs::Int32 current_idx_msg; current_idx_msg.data = car.idx_current;
        current_idx_pub.publish(current_idx_msg);

        updateLogging();
        loop_rate.sleep();
    }

    finishLogging();
    if (g_fire_fd >= 0) close(g_fire_fd);
    return 0;
}
