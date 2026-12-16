#include "tracker.hpp"

#include <yaml-cpp/yaml.h>

#include <tuple>

#include "tools/logger.hpp"
#include "tools/math_tools.hpp"

namespace auto_aim
{
namespace
{
// 推理偶发耗时约100ms时仍保留目标，只有超过200ms才判定为相机长时间中断
constexpr double MAX_FRAME_DT = 0.2;
// 归一化坐标进入最外侧 1/8 区域时视为接近画面边缘
constexpr float EDGE_MARGIN = 0.125F;

// 根据配置模式补齐装甲板优先级，避免未初始化值影响目标排序和接管
ArmorPriority priority_for(ArmorName name, int mode)
{
  if (mode == 2) {
    switch (name) {
      case ArmorName::two:
        return ArmorPriority::first;
      case ArmorName::one:
      case ArmorName::three:
      case ArmorName::four:
      case ArmorName::five:
        return ArmorPriority::second;
      case ArmorName::sentry:
      case ArmorName::outpost:
      case ArmorName::base:
      case ArmorName::not_armor:
        return ArmorPriority::third;
    }
  }

  switch (name) {
    case ArmorName::three:
    case ArmorName::four:
      return ArmorPriority::first;
    case ArmorName::one:
      return ArmorPriority::second;
    case ArmorName::five:
    case ArmorName::sentry:
      return ArmorPriority::third;
    case ArmorName::two:
      return ArmorPriority::forth;
    case ArmorName::outpost:
    case ArmorName::base:
    case ArmorName::not_armor:
      return ArmorPriority::fifth;
  }
  return ArmorPriority::fifth;
}

void set_priorities(std::list<Armor> & armors, int mode)
{
  for (auto & armor : armors) armor.priority = priority_for(armor.name, mode);
}

// 使用归一化中心距离，避免相机分辨率变化后固定像素中心失效
double center_distance(const Armor & armor)
{
  const cv::Point2f image_center(0.5F, 0.5F);
  return cv::norm(armor.center_norm - image_center);
}

bool near_edge(const Armor & armor)
{
  return armor.center_norm.x < EDGE_MARGIN || armor.center_norm.x > 1.0F - EDGE_MARGIN ||
         armor.center_norm.y < EDGE_MARGIN || armor.center_norm.y > 1.0F - EDGE_MARGIN;
}

bool same_target(const Armor & armor, const Target & target)
{
  return armor.name == target.name && armor.type == target.armor_type;
}

const Armor * closest_current_observation(const std::list<Armor> & armors, const Target & target)
{
  const Armor * best = nullptr;
  for (const auto & armor : armors) {
    if (!same_target(armor, target)) continue;
    if (best == nullptr || center_distance(armor) < center_distance(*best)) best = &armor;
  }
  return best;
}
}  // namespace

Tracker::Tracker(const std::string & config_path, Solver & solver)
: solver_{solver},
  detect_count_(0),
  temp_lost_count_(0),
  state_{"lost"},
  pre_state_{"lost"},
  last_timestamp_(std::chrono::steady_clock::now()),
  omni_target_priority_{ArmorPriority::fifth}
{
  auto yaml = YAML::LoadFile(config_path);
  enemy_color_ = (yaml["enemy_color"].as<std::string>() == "red") ? Color::red : Color::blue;
  min_detect_count_ = yaml["min_detect_count"].as<int>();
  max_temp_lost_count_ = yaml["max_temp_lost_count"].as<int>();
  outpost_max_temp_lost_count_ = yaml["outpost_max_temp_lost_count"].as<int>();
  normal_temp_lost_count_ = max_temp_lost_count_;
  if (yaml["mode"]) priority_mode_ = yaml["mode"].as<int>();
}

std::string Tracker::state() const { return state_; }

std::list<Target> Tracker::track(
  std::list<Armor> & armors, std::chrono::steady_clock::time_point t, bool use_enemy_color)
{
  auto dt = tools::delta_time(t, last_timestamp_);
  last_timestamp_ = t;

  // 时间间隔过长，说明可能发生了相机离线
  if (state_ != "lost" && dt > MAX_FRAME_DT) {
    tools::logger()->warn("[Tracker] Large dt: {:.3f}s", dt);
    state_ = "lost";
  }
  // 过滤掉非我方装甲板
  armors.remove_if([&](const auto_aim::Armor & a) { return a.color != enemy_color_; });

  // 过滤前哨站顶部装甲板
  // armors.remove_if([this](const auto_aim::Armor & a) {
  //   return a.name == ArmorName::outpost &&
  //          solver_.oupost_reprojection_error(a, 27.5 * CV_PI / 180.0) <
  //            solver_.oupost_reprojection_error(a, -15 * CV_PI / 180.0);
  // });

  // 先补齐优先级，再在同优先级中选择靠近画面中心的装甲板
  set_priorities(armors, priority_mode_);
  armors.sort([](const Armor & a, const Armor & b) {
    if (near_edge(a) != near_edge(b)) return !near_edge(a);
    if (a.priority != b.priority) return a.priority < b.priority;
    return center_distance(a) < center_distance(b);
  });

  bool found;
  if (state_ == "lost") {
    found = set_target(armors, t);
    reset_pending_candidate();
  }
  else {
    const auto * current_observation = closest_current_observation(armors, target_);
    const bool current_near_edge = current_observation != nullptr && near_edge(*current_observation);
    const Armor * switch_candidate = nullptr;

    // 当前目标进入边缘区时，优先确认画面中心区域的其他目标
    if (current_near_edge) {
      for (const auto & armor : armors) {
        if (!same_target(armor, target_) && !near_edge(armor)) {
          switch_candidate = &armor;
          break;
        }
      }
    }

    // 没有边缘预切换目标时，只允许画面中心区域的高优先级目标主动接管
    if (switch_candidate == nullptr) {
      for (const auto & armor : armors) {
        if (same_target(armor, target_) || near_edge(armor)) continue;
        if (armor.priority < target_.priority) {
          switch_candidate = &armor;
          break;
        }
      }
    }

    if (switch_candidate != nullptr && confirm_candidate(*switch_candidate, 2)) {
      found = set_target(armors, t);
      reset_pending_candidate();
      if (current_near_edge) {
        tools::logger()->debug("auto_aim edge switch to {}", ARMOR_NAMES[switch_candidate->name]);
      } else {
        tools::logger()->debug("auto_aim switch target to {}", ARMOR_NAMES[switch_candidate->name]);
      }
    } else {
      found = update_target(armors, t);

      if (found && switch_candidate == nullptr) {
        reset_pending_candidate();
      } else if (switch_candidate == nullptr && !armors.empty() &&
                 confirm_candidate(armors.front(), 6)) {
        // 低优先级候选需连续确认六帧，避免高优先级目标短暂漏检时造成来回切换
        found = set_target(armors, t);
        reset_pending_candidate();
        tools::logger()->debug("auto_aim relock target {}", ARMOR_NAMES[armors.front().name]);
      } else if (armors.empty()) {
        reset_pending_candidate();
      }
    }
  }

  state_machine(found);

  // 发散检测
  if (state_ != "lost" && target_.diverged()) {
    tools::logger()->debug("[Tracker] Target diverged!");
    state_ = "lost";
    return {};
  }

  // 收敛效果检测：
  if (
    std::accumulate(
      target_.ekf().recent_nis_failures.begin(), target_.ekf().recent_nis_failures.end(), 0) >=
    (0.4 * target_.ekf().window_size)) {
    tools::logger()->debug("[Target] Bad Converge Found!");
    state_ = "lost";
    return {};
  }

  // 短时丢失期间不再向规划器输出旧预测目标，避免云台继续沿旧速度运动
  if (state_ == "lost" || (state_ == "temp_lost" && !found)) return {};

  std::list<Target> targets = {target_};
  return targets;
}

std::tuple<omniperception::DetectionResult, std::list<Target>> Tracker::track(
  const std::vector<omniperception::DetectionResult> & detection_queue, std::list<Armor> & armors,
  std::chrono::steady_clock::time_point t, bool use_enemy_color)
{
  omniperception::DetectionResult switch_target{std::list<Armor>(), t, 0, 0};
  omniperception::DetectionResult temp_target{std::list<Armor>(), t, 0, 0};
  if (!detection_queue.empty()) {
    temp_target = detection_queue.front();
  }

  auto dt = tools::delta_time(t, last_timestamp_);
  last_timestamp_ = t;

  // 时间间隔过长，说明可能发生了相机离线
  if (state_ != "lost" && dt > MAX_FRAME_DT) {
    tools::logger()->warn("[Tracker] Large dt: {:.3f}s", dt);
    state_ = "lost";
  }

  // 先补齐优先级，再在同优先级中选择靠近画面中心的装甲板
  set_priorities(armors, priority_mode_);
  armors.sort([](const Armor & a, const Armor & b) {
    if (a.priority != b.priority) return a.priority < b.priority;
    return center_distance(a) < center_distance(b);
  });

  bool found;
  if (state_ == "lost") {
    found = set_target(armors, t);
  }

  // 此时主相机画面中出现了优先级更高的装甲板，切换目标
  else if (state_ == "tracking" && !armors.empty() && armors.front().priority < target_.priority) {
    found = set_target(armors, t);
    tools::logger()->debug("auto_aim switch target to {}", ARMOR_NAMES[armors.front().name]);
  }

  // 此时全向感知相机画面中出现了优先级更高的装甲板，切换目标
  else if (
    state_ == "tracking" && !temp_target.armors.empty() &&
    temp_target.armors.front().priority < target_.priority && target_.convergened()) {
    state_ = "switching";
    switch_target = omniperception::DetectionResult{
      temp_target.armors, t, temp_target.delta_yaw, temp_target.delta_pitch};
    omni_target_priority_ = temp_target.armors.front().priority;
    found = false;
    tools::logger()->debug("omniperception find higher priority target");
  }

  else if (state_ == "switching") {
    found = !armors.empty() && armors.front().priority == omni_target_priority_;
  }

  else if (state_ == "detecting" && pre_state_ == "switching") {
    found = set_target(armors, t);
  }

  else {
    found = update_target(armors, t);
  }

  pre_state_ = state_;
  // 更新状态机
  state_machine(found);

  // 发散检测
  if (state_ != "lost" && target_.diverged()) {
    tools::logger()->debug("[Tracker] Target diverged!");
    state_ = "lost";
    return {switch_target, {}};  // 返回switch_target和空的targets
  }

  if (state_ == "lost") return {switch_target, {}};  // 返回switch_target和空的targets

  std::list<Target> targets = {target_};
  return {switch_target, targets};
}

bool Tracker::confirm_candidate(const Armor & armor, int required_count)
{
  if (armor.name == pending_name_ && armor.type == pending_type_) {
    pending_candidate_count_++;
  } else {
    pending_name_ = armor.name;
    pending_type_ = armor.type;
    pending_candidate_count_ = 1;
  }
  return pending_candidate_count_ >= required_count;
}

void Tracker::reset_pending_candidate()
{
  pending_name_ = ArmorName::not_armor;
  pending_type_ = ArmorType::small;
  pending_candidate_count_ = 0;
}

void Tracker::state_machine(bool found)
{
  if (state_ == "lost") {
    if (!found) return;

    state_ = "detecting";
    detect_count_ = 1;
  }

  else if (state_ == "detecting") {
    if (found) {
      detect_count_++;
      if (detect_count_ >= min_detect_count_) state_ = "tracking";
    } else {
      detect_count_ = 0;
      state_ = "lost";
    }
  }

  else if (state_ == "tracking") {
    if (found) return;

    temp_lost_count_ = 1;
    state_ = "temp_lost";
  }

  else if (state_ == "switching") {
    if (found) {
      state_ = "detecting";
    } else {
      temp_lost_count_++;
      if (temp_lost_count_ > 200) state_ = "lost";
    }
  }

  else if (state_ == "temp_lost") {
    if (found) {
      state_ = "tracking";
    } else {
      temp_lost_count_++;
      if (target_.name == ArmorName::outpost)
        //前哨站的temp_lost_count需要设置的大一些
        max_temp_lost_count_ = outpost_max_temp_lost_count_;
      else
        max_temp_lost_count_ = normal_temp_lost_count_;

      if (temp_lost_count_ > max_temp_lost_count_) state_ = "lost";
    }
  }
}

bool Tracker::set_target(std::list<Armor> & armors, std::chrono::steady_clock::time_point t)
{
  if (armors.empty()) return false;

  auto & armor = armors.front();
  solver_.solve(armor);

  // 根据兵种优化初始化参数
  auto is_balance = (armor.type == ArmorType::big) &&
                    (armor.name == ArmorName::three || armor.name == ArmorName::four ||
                     armor.name == ArmorName::five);

  if (is_balance) {
    Eigen::VectorXd P0_dig{{1, 64, 1, 64, 1, 64, 0.4, 100, 1, 1, 1}};
    target_ = Target(armor, t, 0.2, 2, P0_dig);
  }

  else if (armor.name == ArmorName::outpost) {
    Eigen::VectorXd P0_dig{{1, 64, 1, 64, 1, 81, 0.4, 100, 1e-4, 0, 0}};
    target_ = Target(armor, t, 0.2765, 3, P0_dig);
  }

  else if (armor.name == ArmorName::base) {
    Eigen::VectorXd P0_dig{{1, 64, 1, 64, 1, 64, 0.4, 100, 1e-4, 0, 0}};
    target_ = Target(armor, t, 0.3205, 3, P0_dig);
  }

  else {
    // 普通四装甲车的半径先验较明确，收紧 r/l 初始方差，避免单板观测把半径模型拉成负值
    Eigen::VectorXd P0_dig{{1, 64, 1, 64, 1, 64, 0.4, 100, 1e-3, 1e-3, 1}};
    target_ = Target(armor, t, 0.2, 4, P0_dig);
  }

  return true;
}

bool Tracker::update_target(std::list<Armor> & armors, std::chrono::steady_clock::time_point t)
{
  target_.predict(t);

  int found_count = 0;
  double min_x = 1e10;  // 画面最左侧
  for (const auto & armor : armors) {
    if (armor.name != target_.name || armor.type != target_.armor_type) continue;
    found_count++;
    min_x = armor.center.x < min_x ? armor.center.x : min_x;
  }

  if (found_count == 0) return false;

  for (auto & armor : armors) {
    if (
      armor.name != target_.name || armor.type != target_.armor_type
      //  || armor.center.x != min_x
    )
      continue;

    solver_.solve(armor);

    target_.update(armor);
  }

  return true;
}

}  // namespace auto_aim
