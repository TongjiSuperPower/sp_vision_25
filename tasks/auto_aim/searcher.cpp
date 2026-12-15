#include "searcher.hpp"

#include <algorithm>
#include <cmath>

#include "tools/math_tools.hpp"

namespace auto_aim
{
namespace
{
constexpr double SEARCH_DELAY_S = 0.4;
constexpr double SEGMENT_DURATION_S = 0.65;
constexpr double YAW_AMPLITUDE_RAD = 30.0 / 57.3;
// 世界坐标 pitch 向上为负：搜索时在最后瞄准姿态基础上额外抬头8°
constexpr double SEARCH_PITCH_RAISE_RAD = 8.0 / 57.3;
constexpr double PITCH_AMPLITUDE_RAD = 3.0 / 57.3;
constexpr int SEGMENT_COUNT = 10;

// 从当前位置进入 W，再沿原路径返回，端点速度连续且不会从最右侧突然跳回左侧
constexpr double YAW_POINTS[SEGMENT_COUNT + 1] = {
  0.0,
  -1.0,
  -0.5,
  0.0,
  0.5,
  1.0,
  0.5,
  0.0,
  -0.5,
  -1.0,
  0.0};
constexpr double PITCH_POINTS[SEGMENT_COUNT + 1] = {
  0.0,
  1.0,
  -1.0,
  1.0,
  -1.0,
  1.0,
  -1.0,
  1.0,
  -1.0,
  1.0,
  0.0};

double pitch_offset_for_point(int index)
{
  // 首尾保持最后姿态，进入搜索后在抬高8°的基础上上下摆动3°
  if (index == 0 || index == SEGMENT_COUNT) return 0.0;
  return -SEARCH_PITCH_RAISE_RAD + PITCH_POINTS[index] * PITCH_AMPLITUDE_RAD;
}

Plan hold_plan(double yaw, double pitch)
{
  Plan plan{};
  plan.control = true;
  plan.fire = false;
  plan.target_yaw = plan.yaw = static_cast<float>(tools::limit_rad(yaw));
  plan.target_pitch = plan.pitch = static_cast<float>(pitch);
  return plan;
}
}  // namespace

void Searcher::observe_target(const Plan & plan, std::chrono::steady_clock::time_point now)
{
  if (!plan.control) return;

  had_target_ = true;
  searching_ = false;
  has_missing_since_ = true;
  missing_since_ = now;
  last_yaw_ = plan.yaw;
  last_pitch_ = plan.pitch;
  base_yaw_ = plan.yaw;
  base_pitch_ = plan.pitch;
}

Plan Searcher::search(
  std::chrono::steady_clock::time_point now, double current_yaw, double current_pitch)
{
  if (!has_missing_since_) {
    has_missing_since_ = true;
    missing_since_ = now;
  }

  const double missing_time = tools::delta_time(now, missing_since_);
  if (!searching_ && missing_time < SEARCH_DELAY_S) {
    if (had_target_) return hold_plan(last_yaw_, last_pitch_);
    return hold_plan(current_yaw, current_pitch);
  }

  if (!searching_) {
    searching_ = true;
    search_start_ = now;
    if (!had_target_) {
      base_yaw_ = current_yaw;
      base_pitch_ = current_pitch;
    }
  }

  const double elapsed = tools::delta_time(now, search_start_);
  const int segment = static_cast<int>(elapsed / SEGMENT_DURATION_S) % SEGMENT_COUNT;
  const double u = std::fmod(elapsed, SEGMENT_DURATION_S) / SEGMENT_DURATION_S;
  const double smooth = u * u * (3.0 - 2.0 * u);

  const double yaw_start = YAW_POINTS[segment] * YAW_AMPLITUDE_RAD;
  const double yaw_end = YAW_POINTS[segment + 1] * YAW_AMPLITUDE_RAD;
  const double pitch_start = pitch_offset_for_point(segment);
  const double pitch_end = pitch_offset_for_point(segment + 1);

  Plan plan{};
  plan.control = true;
  plan.fire = false;
  plan.target_yaw = plan.yaw =
    static_cast<float>(tools::limit_rad(base_yaw_ + yaw_start + smooth * (yaw_end - yaw_start)));
  plan.target_pitch = plan.pitch = static_cast<float>(
    std::clamp(base_pitch_ + pitch_start + smooth * (pitch_end - pitch_start), -1.2, 1.2));
  return plan;
}
}  // namespace auto_aim
