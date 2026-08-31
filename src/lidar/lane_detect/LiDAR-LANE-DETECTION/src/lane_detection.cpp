/**
 * @author Seongchang Park (scsc1125@gmail.com)
 * @date 2022-04-14 20:04
 */
#include <lidar_lane_detection/lane_detection.h>

int section = 0;

LaneDetector::LaneDetector()
{
  bool init_result = init();
  ROS_ASSERT(init_result);

  theta_r = 180 * M_PI / 180;
}

LaneDetector::~LaneDetector()
{
}

// Init function
bool LaneDetector::init()
{
  os1_sub_ = nh_.subscribe("velodyne_points", 10, &LaneDetector::OS1PointCloudCallback, this);
  section_sub_ = nh_.subscribe("/section", 10, &LaneDetector::sectionCallback, this);
  origin_pub_ = nh_.advertise<sensor_msgs::PointCloud2>("/origin_output", 10);
  lane_pub_ = nh_.advertise<sensor_msgs::PointCloud2>("/lane_output", 10);
  lane_udp_pub_ = nh_.advertise<lidar_msgs::Lane>("/lane_pcl_parsed", 10);

  return true;
}

void LaneDetector::sectionCallback(const std_msgs::Int32::ConstPtr& sec_msgs)
{
  section = sec_msgs->data;
}

// Callback 함수 for OS1 point cloud msgs
void LaneDetector::OS1PointCloudCallback(const sensor_msgs::PointCloud2::ConstPtr& cloud_msgs)
{
  // 포인트 클라우드를 PCL의 포인트 클라우드 형식으로 변환
  pcl::PointCloud<pcl::PointXYZI>::Ptr cloud_ptr(new pcl::PointCloud<pcl::PointXYZI>);
  pcl::PointCloud<pcl::PointXYZI>::Ptr cloud_filtered_ptr(new pcl::PointCloud<pcl::PointXYZI>);

  pcl::fromROSMsg(*cloud_msgs, *cloud_ptr);

  // x, y, z 방향으로 탐지 범위를 제한하는 CropBox 필터 추가
  pcl::CropBox<pcl::PointXYZI> crop_filter;
  crop_filter.setInputCloud(cloud_ptr);

  // x, y, z 범위 설정
  crop_filter.setMin(Eigen::Vector4f(0.0, -4.0, -1.0, 1.0));  // x_min, y_min, z_min
  crop_filter.setMax(Eigen::Vector4f(10.0, 4.0, 1.0, 1.0));     // x_max, y_max, z_max

  // 필터링 적용
  crop_filter.filter(*cloud_filtered_ptr);

  constexpr float kFilterResolution = 0.1; // 0.2 -> voxel leaf size
  const Eigen::Vector4f kMinPoint(-50, -6, -3, 1);
  const Eigen::Vector4f kMaxPoint(60, 6.5, 4, 1);
  auto filter_cloud = FilterCloud(cloud_filtered_ptr, kFilterResolution, kMinPoint, kMaxPoint);

  constexpr int kMaxIterations = 3000;
  constexpr float kDistanceThreshold = 0.1;
  auto segment_cloud = SegmentPlane(filter_cloud, kMaxIterations, kDistanceThreshold);

  pcl::PassThrough<pcl::PointXYZI> pass;
  pass.setInputCloud(segment_cloud.second);
  pass.setFilterFieldName("intensity");
  pass.setFilterLimits(50, 150);
  pass.filter(*cloud_filtered_ptr);

  //std::cout << "lane size: " << cloud_filtered_ptr->size() << std::endl;

  auto lane_msgs = lidar_msgs::Lane();

  for (int i = 0; i < cloud_filtered_ptr->size(); i++)
  {
    lidar_msgs::PointStamped point;
    point.x = cloud_filtered_ptr->points[i].x;
    point.y = cloud_filtered_ptr->points[i].y;
    point.z = cloud_filtered_ptr->points[i].z;
    point.intensity = cloud_filtered_ptr->points[i].intensity;

    lane_msgs.points.push_back(point);

    std::cout << "Published Point " << i << ": x=" << point.x << ", y=" << point.y << std::endl;
  }

  lane_udp_pub_.publish(lane_msgs);

  // 원래 데이터 publish 위해서
  sensor_msgs::PointCloud2 origin_point_cloud;
  pcl::toROSMsg(*cloud_ptr, origin_point_cloud);

  pcl::toROSMsg(*cloud_filtered_ptr, ros_output_);
  ros_output_.header.frame_id = "velodyne";

  lane_pub_.publish(ros_output_);
  origin_pub_.publish(origin_point_cloud);
}

pcl::PointCloud<pcl::PointXYZI>::Ptr LaneDetector::FilterCloud(const pcl::PointCloud<pcl::PointXYZI>::Ptr& cloud,
                                                               float filterRes, const Eigen::Vector4f& minPoint, const Eigen::Vector4f& maxPoint)
{
  /*** Voxel grid point reduction and region based filtering ***/
  pcl::PointCloud<pcl::PointXYZI>::Ptr filtered_cloud(new pcl::PointCloud<pcl::PointXYZI>());

  // Filter point cloud that is out of region of interest
  pcl::CropBox<pcl::PointXYZI> region(true);
  region.setMin(minPoint);
  region.setMax(maxPoint);
  region.setInputCloud(cloud); // filtered_cloud
  region.filter(*filtered_cloud); // filtered_cloud

  std::vector<int> indices;

  // Filter point cloud on the roof of host vehicle
  region.setMin(Eigen::Vector4f(-2, -0.9, -1.9, 1)); // -1.5 1.7 -1 1
  region.setMax(Eigen::Vector4f(2.2, 0.9, 0, 1));    // 2.6 1.7 -0.4 1
  region.setInputCloud(filtered_cloud);              // filtered_cloud
  region.filter(indices);

  pcl::PointIndices::Ptr inliers(new pcl::PointIndices());
  for (int index : indices)
  {
    inliers->indices.push_back(index);
  }

  // Create the filtering object
  pcl::ExtractIndices<pcl::PointXYZI> extract;
  // Extract the point cloud on roof
  extract.setInputCloud(filtered_cloud);
  extract.setIndices(inliers);
  extract.setNegative(true); // true
  extract.filter(*filtered_cloud);

  return filtered_cloud;
}

std::pair<pcl::PointCloud<pcl::PointXYZI>::Ptr, pcl::PointCloud<pcl::PointXYZI>::Ptr> LaneDetector::SeparateClouds(
    const pcl::PointIndices::Ptr &inliers, const pcl::PointCloud<pcl::PointXYZI>::Ptr &cloud)
{
  // Create two new point clouds, one cloud with obstacles and other with segmented plane
  pcl::PointCloud<pcl::PointXYZI>::Ptr obstacle_cloud(new pcl::PointCloud<pcl::PointXYZI>());
  pcl::PointCloud<pcl::PointXYZI>::Ptr plane_cloud(new pcl::PointCloud<pcl::PointXYZI>());

  // Copy inliers point cloud as plane
  for (int index : inliers->indices)
  {
    plane_cloud->points.push_back(cloud->points[index]);
  }

  // Create the filtering object
  pcl::ExtractIndices<pcl::PointXYZI> extract;
  // Extract the inliers so that we can get obstacles point cloud
  extract.setInputCloud(cloud);
  extract.setIndices(inliers);
  extract.setNegative(true);
  extract.filter(*obstacle_cloud);

  std::pair<pcl::PointCloud<pcl::PointXYZI>::Ptr, pcl::PointCloud<pcl::PointXYZI>::Ptr> segResult(obstacle_cloud, plane_cloud);
  return segResult;
}

// Use the pair object to hold your segmented results for the obstacle point cloud and the road point cloud
std::pair<pcl::PointCloud<pcl::PointXYZI>::Ptr, pcl::PointCloud<pcl::PointXYZI>::Ptr> LaneDetector::SegmentPlane(const pcl::PointCloud<pcl::PointXYZI>::Ptr &cloud, int maxIterations, float distanceThreshold)
{
  // Time segmentation process
  // auto startTime = std::chrono::steady_clock::now();

  /*** PCL IMPLEMENTATION START ***/
  // Create the segmentation object
  pcl::SACSegmentation<pcl::PointXYZI> seg;
  pcl::PointIndices::Ptr inliers(new pcl::PointIndices());
  pcl::ModelCoefficients::Ptr coefficients(new pcl::ModelCoefficients());

  // Optional
  seg.setOptimizeCoefficients(true);
  // Mandatory
  seg.setModelType(pcl::SACMODEL_PLANE);
  seg.setMethodType(pcl::SAC_RANSAC);
  seg.setMaxIterations(maxIterations);
  seg.setDistanceThreshold(distanceThreshold);

  // Segment the largest planar component from the input cloud
  seg.setInputCloud(cloud);
  seg.segment(*inliers, *coefficients);

  if (inliers->indices.empty())
  {
    std::cerr << "Could not estimate a planar model for the given dataset" << std::endl;
  }

  /*auto endTime = std::chrono::steady_clock::now();
  auto elapsedTime = std::chrono::duration_cast<std::chrono::milliseconds>(endTime - startTime);
  std::cout << "plane segmentation took " << elapsedTime.count() << " milliseconds" << std::endl;*/

  std::pair<pcl::PointCloud<pcl::PointXYZI>::Ptr, pcl::PointCloud<pcl::PointXYZI>::Ptr> segResult = SeparateClouds(inliers, cloud);
  return segResult;
}
