// Copyright 2021 DeepMind Technologies Limited
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// !!! hack code: make glfw_adapter.window_ public
#define private public
#include "glfw_adapter.h"
#undef private

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <array>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <thread>
#include <fstream>
#include <ctime>
#include <iomanip>
#include <sstream>


#include <mujoco/mujoco.h>
#include "simulate.h"
#include "array_safety.h"
#include "unitree_sdk2_bridge.h"
#include "param.h"
#include "plot_helper.h"


#define MUJOCO_PLUGIN_DIR "mujoco_plugin"
#define NUM_MOTOR_IDL_GO 20
inline std::string current_csv_path;
inline std::string current_record_dir;

extern "C"
{
#if defined(_WIN32) || defined(__CYGWIN__)
#include <windows.h>
#else
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif
#include <sys/errno.h>
#include <unistd.h>
#endif
}

class ElasticBand
{
public:
  ElasticBand(){};
  void Advance(std::vector<double> x, std::vector<double> dx)
  {
    std::vector<double> delta_x = {0.0, 0.0, 0.0};
    delta_x[0] = point_[0] - x[0];
    delta_x[1] = point_[1] - x[1];
    delta_x[2] = point_[2] - x[2];
    double distance = sqrt(delta_x[0] * delta_x[0] + delta_x[1] * delta_x[1] + delta_x[2] * delta_x[2]);

    std::vector<double> direction = {0.0, 0.0, 0.0};
    direction[0] = delta_x[0] / distance;
    direction[1] = delta_x[1] / distance;
    direction[2] = delta_x[2] / distance;

    double v = dx[0] * direction[0] + dx[1] * direction[1] + dx[2] * direction[2];

    f_[0] = (stiffness_ * (distance - length_) - damping_ * v) * direction[0];
    f_[1] = (stiffness_ * (distance - length_) - damping_ * v) * direction[1];
    f_[2] = (stiffness_ * (distance - length_) - damping_ * v) * direction[2];
  }


  double stiffness_ = 200;
  double damping_ = 100;
  std::vector<double> point_ = {0, 0, 3};
  double length_ = 0.0;
  bool enable_ = true;
  std::vector<double> f_ = {0, 0, 0};
};
inline ElasticBand elastic_band;
// ================= CSV LOGGER =================
class CsvLogger {
public:
  struct Vec2 {
    double x;
    double y;
  };

  void open(const std::string& filename, mjModel* m) {
    file_.open(filename);
    if (!file_.is_open()) {
      std::cerr << "Failed to open joint_data.csv\n";
      return;
    }

    // body positions: keep original ankle links
    foot_pos_names_ = {"left_ankle_roll_link", "right_ankle_roll_link"};
    foot_pos_body_ids_.clear();
    for (const auto& name : foot_pos_names_) {
      int id = mj_name2id(m, mjOBJ_BODY, name.c_str());
      foot_pos_body_ids_.push_back(id);
    }

    // contact force: support both original and replaced G1 feet
    contact_body_names_ = {
        "left_ankle_roll_link",
        "left_L_metatarsal_bone",
        "left_R_metatarsal_bone",
        "left_foot_frame",
        "right_ankle_roll_link",
        "right_L_metatarsal_bone",
        "right_R_metatarsal_bone",
        "right_foot_frame",
    };
    contact_body_ids_.clear();
    for (const auto& name : contact_body_names_) {
      int id = mj_name2id(m, mjOBJ_BODY, name.c_str());
      contact_body_ids_.push_back(id);
    }
    BuildGeomMaps(m);
    BuildSupportGeomMasks(m);

    file_ << "time";
    for (int i = 0; i < m->nq; i++)  file_ << ",qpos_" << i;
    for (int i = 0; i < m->nv; i++)  file_ << ",qvel_" << i;
    file_ << ",base_roll,base_pitch,base_yaw";
    file_ << ",base_vx,base_vy,base_vxy,base_wz";
    for (int i = 0; i < m->nu; i++)  file_ << ",torque_" << i;
    file_ << ",motor_total_power";

    // add foot position columns (x, y, z) for each foot
    for (const auto &name : foot_pos_names_) {
      file_ << "," << name << "_x" << "," << name << "_y" << "," << name << "_z";
    }
    for (const auto &name : contact_body_names_) {
      file_ << "," << name << "_contact_fx"
            << "," << name << "_contact_fy"
            << "," << name << "_contact_fz";
    }
    file_ << ",left_support_area,right_support_area";

    file_ << "\n";
  }

  void write(mjModel* m, mjData* d) {
    if (!file_.is_open()) return;

    file_ << d->time;
    for (int i = 0; i < m->nq; i++) file_ << "," << d->qpos[i];
    for (int i = 0; i < m->nv; i++) file_ << "," << d->qvel[i];

    double base_roll = 0.0;
    double base_pitch = 0.0;
    double base_yaw = 0.0;
    if (m->nq > 6) {
      double qw = static_cast<double>(d->qpos[3]);
      double qx = static_cast<double>(d->qpos[4]);
      double qy = static_cast<double>(d->qpos[5]);
      double qz = static_cast<double>(d->qpos[6]);

      const double qnorm = std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
      if (qnorm > 1e-12) {
        qw /= qnorm;
        qx /= qnorm;
        qy /= qnorm;
        qz /= qnorm;
      }

      const double sinr_cosp = 2.0 * (qw * qx + qy * qz);
      const double cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy);
      base_roll = std::atan2(sinr_cosp, cosr_cosp);

      double sinp = 2.0 * (qw * qy - qz * qx);
      if (sinp > 1.0) sinp = 1.0;
      if (sinp < -1.0) sinp = -1.0;
      base_pitch = std::asin(sinp);

      const double siny_cosp = 2.0 * (qw * qz + qx * qy);
      const double cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz);
      base_yaw = std::atan2(siny_cosp, cosy_cosp);
    }
    file_ << "," << base_roll << "," << base_pitch << "," << base_yaw;

    const double base_vx = (m->nv > 0) ? static_cast<double>(d->qvel[0]) : 0.0;
    const double base_vy = (m->nv > 1) ? static_cast<double>(d->qvel[1]) : 0.0;
    const double base_wz = (m->nv > 5) ? static_cast<double>(d->qvel[5]) : 0.0;
    const double base_vxy = std::sqrt(base_vx * base_vx + base_vy * base_vy);
    file_ << "," << base_vx << "," << base_vy << "," << base_vxy << "," << base_wz;

    for (int i = 0; i < m->nu; i++) file_ << "," << d->actuator_force[i];
    double motor_total_power = 0.0;
    for (int i = 0; i < m->nv; ++i) {
      motor_total_power += static_cast<double>(d->qfrc_actuator[i] * d->qvel[i]);
    }
    file_ << "," << motor_total_power;

    // write foot positions from d->xpos (layout per body: x,y,z)
    if (d->xpos) {
      for (size_t i = 0; i < foot_pos_body_ids_.size(); ++i) {
        int bid = foot_pos_body_ids_[i];
        if (bid >= 0) {
          int base = bid * 3;
          file_ << "," << d->xpos[base + 0] << "," << d->xpos[base + 1] << "," << d->xpos[base + 2];
        } else {
          // if this specific name not present, write zeros (keeps column alignment)
          file_ << ",0,0,0";
        }
      }
    } else {
      for (size_t i = 0; i < foot_pos_body_ids_.size(); ++i) file_ << ",0,0,0";
    }

    std::vector<std::array<double, 3>> foot_contact_forces(
        contact_body_names_.size(), {0.0, 0.0, 0.0});
    std::vector<Vec2> left_support_points;
    std::vector<Vec2> right_support_points;
    const double kMinContactNormal = 1e-3;
    for (int cid = 0; cid < d->ncon; ++cid) {
      const mjContact& contact = d->contact[cid];
      const int geom1 = contact.geom1;
      const int geom2 = contact.geom2;
      if (geom1 < 0 || geom2 < 0 || geom1 >= m->ngeom || geom2 >= m->ngeom) {
        continue;
      }

      const bool geom1_ground = geom_is_ground_[geom1] != 0;
      const bool geom2_ground = geom_is_ground_[geom2] != 0;
      const int geom1_foot = geom_to_contact_index_[geom1];
      const int geom2_foot = geom_to_contact_index_[geom2];

      int foot_idx = -1;
      double sign = 0.0;
      if (geom1_foot >= 0 && geom2_ground) {
        foot_idx = geom1_foot;
        sign = -1.0;  // force on geom1
      } else if (geom2_foot >= 0 && geom1_ground) {
        foot_idx = geom2_foot;
        sign = 1.0;   // force on geom2
      } else {
        continue;
      }

      mjtNum contact_wrench[6] = {0};
      mj_contactForce(m, d, cid, contact_wrench);

      mjtNum f_local[3] = {
          static_cast<mjtNum>(sign * contact_wrench[0]),
          static_cast<mjtNum>(sign * contact_wrench[1]),
          static_cast<mjtNum>(sign * contact_wrench[2]),
      };
      mjtNum f_world[3] = {0, 0, 0};
      mju_mulMatVec3(f_world, contact.frame, f_local);

      foot_contact_forces[foot_idx][0] += static_cast<double>(f_world[0]);
      foot_contact_forces[foot_idx][1] += static_cast<double>(f_world[1]);
      foot_contact_forces[foot_idx][2] += static_cast<double>(f_world[2]);

      if (std::abs(static_cast<double>(contact_wrench[0])) > kMinContactNormal) {
        int support_side = 0;
        if (geom1_ground && !geom2_ground) {
          if (geom_is_left_support_[geom2]) {
            support_side = -1;
          } else if (geom_is_right_support_[geom2]) {
            support_side = 1;
          }
        } else if (geom2_ground && !geom1_ground) {
          if (geom_is_left_support_[geom1]) {
            support_side = -1;
          } else if (geom_is_right_support_[geom1]) {
            support_side = 1;
          }
        }
        if (support_side != 0) {
          Vec2 p{static_cast<double>(contact.pos[0]), static_cast<double>(contact.pos[1])};
          if (support_side < 0) {
            left_support_points.push_back(p);
          } else {
            right_support_points.push_back(p);
          }
        }
      }
    }

    for (const auto& force : foot_contact_forces) {
      file_ << "," << force[0] << "," << force[1] << "," << force[2];
    }
    const double left_support_area = ConvexHullArea(left_support_points);
    const double right_support_area = ConvexHullArea(right_support_points);
    file_ << "," << left_support_area << "," << right_support_area;

    file_ << "\n";
  }

  void close() {
    if (file_.is_open()) file_.close();
  }

private:
  static double Cross(const Vec2& o, const Vec2& a, const Vec2& b) {
    return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
  }

  static double PolygonArea(const std::vector<Vec2>& poly) {
    if (poly.size() < 3) return 0.0;
    double area = 0.0;
    for (size_t i = 0; i < poly.size(); ++i) {
      size_t j = (i + 1) % poly.size();
      area += poly[i].x * poly[j].y - poly[j].x * poly[i].y;
    }
    return 0.5 * area;
  }

  static double ConvexHullArea(std::vector<Vec2> pts) {
    if (pts.size() < 3) return 0.0;
    std::sort(pts.begin(), pts.end(), [](const Vec2& a, const Vec2& b) {
      if (a.x == b.x) return a.y < b.y;
      return a.x < b.x;
    });
    pts.erase(std::unique(pts.begin(), pts.end(), [](const Vec2& a, const Vec2& b) {
      return a.x == b.x && a.y == b.y;
    }), pts.end());
    if (pts.size() < 3) return 0.0;

    std::vector<Vec2> hull;
    for (const auto& p : pts) {
      while (hull.size() >= 2 &&
             Cross(hull[hull.size() - 2], hull[hull.size() - 1], p) <= 0.0) {
        hull.pop_back();
      }
      hull.push_back(p);
    }
    size_t lower_size = hull.size();
    for (int i = static_cast<int>(pts.size()) - 2; i >= 0; --i) {
      const auto& p = pts[static_cast<size_t>(i)];
      while (hull.size() > lower_size &&
             Cross(hull[hull.size() - 2], hull[hull.size() - 1], p) <= 0.0) {
        hull.pop_back();
      }
      hull.push_back(p);
    }
    if (!hull.empty()) {
      hull.pop_back();
    }
    return std::abs(PolygonArea(hull));
  }

  void BuildSupportGeomMasks(mjModel* m) {
    geom_is_left_support_.assign(m->ngeom, 0);
    geom_is_right_support_.assign(m->ngeom, 0);

    auto mark_geoms = [&](const char** names, size_t count, std::vector<uint8_t>& mask) {
      for (size_t i = 0; i < count; ++i) {
        int gid = mj_name2id(m, mjOBJ_GEOM, names[i]);
        if (gid >= 0 && gid < m->ngeom) {
          mask[gid] = 1;
        }
      }
    };

    const bool has_left_p1 = (mj_name2id(m, mjOBJ_GEOM, "left_p1") >= 0);
    const bool has_right_p1 = (mj_name2id(m, mjOBJ_GEOM, "right_p1") >= 0);
    const bool use_sphere_points = has_left_p1 || has_right_p1;

    const char* left_pads[] = {"left_pad1", "left_pad2", "left_pad3"};
    const char* right_pads[] = {"right_pad1", "right_pad2", "right_pad3"};
    mark_geoms(left_pads, 3, geom_is_left_support_);
    mark_geoms(right_pads, 3, geom_is_right_support_);

    if (use_sphere_points) {
      const char* left_points[] = {"left_p1", "left_p2", "left_p3", "left_p4"};
      const char* right_points[] = {"right_p1", "right_p2", "right_p3", "right_p4"};
      mark_geoms(left_points, 4, geom_is_left_support_);
      mark_geoms(right_points, 4, geom_is_right_support_);
    }
  }

  void BuildGeomMaps(mjModel* m) {
    geom_to_contact_index_.assign(m->ngeom, -1);
    geom_is_ground_.assign(m->ngeom, 0);

    int robot_root_body = -1;
    for (int body_id : contact_body_ids_) {
      if (body_id >= 0) {
        int cur = body_id;
        int parent = m->body_parentid[cur];
        while (parent > 0) {
          cur = parent;
          parent = m->body_parentid[cur];
        }
        robot_root_body = cur;
        break;
      }
    }

    for (int geom_id = 0; geom_id < m->ngeom; ++geom_id) {
      int body_id = m->geom_bodyid[geom_id];
      if (body_id == 0) {
        geom_is_ground_[geom_id] = 1;
      } else if (robot_root_body >= 0) {
        int cur = body_id;
        bool is_robot_body = false;
        while (cur > 0) {
          if (cur == robot_root_body) {
            is_robot_body = true;
            break;
          }
          cur = m->body_parentid[cur];
        }
        if (!is_robot_body) {
          geom_is_ground_[geom_id] = 1;
        }
      }

      int cur_body = body_id;
      while (cur_body > 0) {
        bool matched = false;
        for (size_t foot_idx = 0; foot_idx < contact_body_ids_.size(); ++foot_idx) {
          if (contact_body_ids_[foot_idx] == cur_body) {
            geom_to_contact_index_[geom_id] = static_cast<int>(foot_idx);
            matched = true;
            break;
          }
        }
        if (matched) break;
        cur_body = m->body_parentid[cur_body];
      }
    }
  }

  std::vector<std::string> foot_pos_names_;
  std::vector<int> foot_pos_body_ids_;
  std::vector<std::string> contact_body_names_;
  std::vector<int> contact_body_ids_;
  std::vector<int> geom_to_contact_index_;
  std::vector<uint8_t> geom_is_ground_;
  std::vector<uint8_t> geom_is_left_support_;
  std::vector<uint8_t> geom_is_right_support_;
  std::ofstream file_;
};

inline CsvLogger csv_logger;
inline bool recording_enabled = false;
inline double record_start_time = 0.0;
inline double record_duration = 3.0;  // 3 seconds
inline int record_step_counter = 0;
inline std::string current_record_name;

inline std::string get_record_dir_name()
{
  auto now = std::time(nullptr);
  std::tm* tm_now = std::localtime(&now);

  std::ostringstream oss;
  oss << param::config.robot
      << "_mujoco_data_"
      << (tm_now->tm_year + 1900) << "_"
      << (tm_now->tm_mon + 1) << "_"
      << tm_now->tm_mday << "_"
      << tm_now->tm_hour << "_"
      << tm_now->tm_min << "_"
      << tm_now->tm_sec;
  return oss.str();
}



namespace
{
  namespace mj = ::mujoco;
  namespace mju = ::mujoco::sample_util;

  // constants
  const double syncMisalign = 0.1;       // maximum mis-alignment before re-sync (simulation seconds)
  const double simRefreshFraction = 0.7; // fraction of refresh available for simulation
  const int kErrorLength = 1024;         // load error string length

  // model and data
  mjModel *m = nullptr;
  mjData *d = nullptr;

  // control noise variables
  mjtNum *ctrlnoise = nullptr;

  using Seconds = std::chrono::duration<double>;

  //---------------------------------------- plugin handling -----------------------------------------

  // return the path to the directory containing the current executable
  // used to determine the location of auto-loaded plugin libraries
  std::string getExecutableDir()
  {
#if defined(_WIN32) || defined(__CYGWIN__)
    constexpr char kPathSep = '\\';
    std::string realpath = [&]() -> std::string
    {
      std::unique_ptr<char[]> realpath(nullptr);
      DWORD buf_size = 128;
      bool success = false;
      while (!success)
      {
        realpath.reset(new (std::nothrow) char[buf_size]);
        if (!realpath)
        {
          std::cerr << "cannot allocate memory to store executable path\n";
          return "";
        }

        DWORD written = GetModuleFileNameA(nullptr, realpath.get(), buf_size);
        if (written < buf_size)
        {
          success = true;
        }
        else if (written == buf_size)
        {
          // realpath is too small, grow and retry
          buf_size *= 2;
        }
        else
        {
          std::cerr << "failed to retrieve executable path: " << GetLastError() << "\n";
          return "";
        }
      }
      return realpath.get();
    }();
#else
    constexpr char kPathSep = '/';
#if defined(__APPLE__)
    std::unique_ptr<char[]> buf(nullptr);
    {
      std::uint32_t buf_size = 0;
      _NSGetExecutablePath(nullptr, &buf_size);
      buf.reset(new char[buf_size]);
      if (!buf)
      {
        std::cerr << "cannot allocate memory to store executable path\n";
        return "";
      }
      if (_NSGetExecutablePath(buf.get(), &buf_size))
      {
        std::cerr << "unexpected error from _NSGetExecutablePath\n";
      }
    }
    const char *path = buf.get();
#else
    const char *path = "/proc/self/exe";
#endif
    std::string realpath = [&]() -> std::string
    {
      std::unique_ptr<char[]> realpath(nullptr);
      std::uint32_t buf_size = 128;
      bool success = false;
      while (!success)
      {
        realpath.reset(new (std::nothrow) char[buf_size]);
        if (!realpath)
        {
          std::cerr << "cannot allocate memory to store executable path\n";
          return "";
        }

        std::size_t written = readlink(path, realpath.get(), buf_size);
        if (written < buf_size)
        {
          realpath.get()[written] = '\0';
          success = true;
        }
        else if (written == -1)
        {
          if (errno == EINVAL)
          {
            // path is already not a symlink, just use it
            return path;
          }

          std::cerr << "error while resolving executable path: " << strerror(errno) << '\n';
          return "";
        }
        else
        {
          // realpath is too small, grow and retry
          buf_size *= 2;
        }
      }
      return realpath.get();
    }();
#endif

    if (realpath.empty())
    {
      return "";
    }

    for (std::size_t i = realpath.size() - 1; i > 0; --i)
    {
      if (realpath.c_str()[i] == kPathSep)
      {
        return realpath.substr(0, i);
      }
    }

    // don't scan through the entire file system's root
    return "";
  }

  // scan for libraries in the plugin directory to load additional plugins
  void scanPluginLibraries()
  {
    // check and print plugins that are linked directly into the executable
    int nplugin = mjp_pluginCount();
    if (nplugin)
    {
      std::printf("Built-in plugins:\n");
      for (int i = 0; i < nplugin; ++i)
      {
        std::printf("    %s\n", mjp_getPluginAtSlot(i)->name);
      }
    }

    // define platform-specific strings
#if defined(_WIN32) || defined(__CYGWIN__)
    const std::string sep = "\\";
#else
    const std::string sep = "/";
#endif

    // try to open the ${EXECDIR}/plugin directory
    // ${EXECDIR} is the directory containing the simulate binary itself
    const std::string executable_dir = getExecutableDir();
    if (executable_dir.empty())
    {
      return;
    }

    const std::string plugin_dir = getExecutableDir() + sep + MUJOCO_PLUGIN_DIR;
    mj_loadAllPluginLibraries(
        plugin_dir.c_str(), +[](const char *filename, int first, int count)
                            {
        std::printf("Plugins registered by library '%s':\n", filename);
        for (int i = first; i < first + count; ++i) {
          std::printf("    %s\n", mjp_getPluginAtSlot(i)->name);
        } });
  }

  //------------------------------------------- simulation -------------------------------------------

  mjModel *LoadModel(const char *file, mj::Simulate &sim)
  {
    // this copy is needed so that the mju::strlen call below compiles
    char filename[mj::Simulate::kMaxFilenameLength];
    mju::strcpy_arr(filename, file);

    // make sure filename is not empty
    if (!filename[0])
    {
      return nullptr;
    }

    // load and compile
    char loadError[kErrorLength] = "";
    mjModel *mnew = 0;
    if (mju::strlen_arr(filename) > 4 &&
        !std::strncmp(filename + mju::strlen_arr(filename) - 4, ".mjb",
                      mju::sizeof_arr(filename) - mju::strlen_arr(filename) + 4))
    {
      mnew = mj_loadModel(filename, nullptr);
      if (!mnew)
      {
        mju::strcpy_arr(loadError, "could not load binary model");
      }
    }
    else
    {
      mnew = mj_loadXML(filename, nullptr, loadError, kErrorLength);
      // remove trailing newline character from loadError
      if (loadError[0])
      {
        int error_length = mju::strlen_arr(loadError);
        if (loadError[error_length - 1] == '\n')
        {
          loadError[error_length - 1] = '\0';
        }
      }
    }

    mju::strcpy_arr(sim.load_error, loadError);

    if (!mnew)
    {
      std::printf("%s\n", loadError);
      return nullptr;
    }

    // compiler warning: print and pause
    if (loadError[0])
    {
      // mj_forward() below will print the warning message
      std::printf("Model compiled, but simulation warning (paused):\n  %s\n", loadError);
      sim.run = 0;
    }

    return mnew;
  }

  // simulate in background thread (while rendering in main thread)
  void PhysicsLoop(mj::Simulate &sim)
  {
    // cpu-sim syncronization point
    std::chrono::time_point<mj::Simulate::Clock> syncCPU;
    mjtNum syncSim = 0;

    // ChannelFactory::Instance()->Init(0);
    // UnitreeDds ud(d);

    // run until asked to exit
    while (!sim.exitrequest.load())
    {
      if (sim.droploadrequest.load())
      {
        sim.LoadMessage(sim.dropfilename);
        mjModel *mnew = LoadModel(sim.dropfilename, sim);
        sim.droploadrequest.store(false);

        mjData *dnew = nullptr;
        if (mnew)
          dnew = mj_makeData(mnew);
        if (dnew)
        {
          sim.Load(mnew, dnew, sim.dropfilename);

          mj_deleteData(d);
          mj_deleteModel(m);

          m = mnew;
          d = dnew;
          mj_forward(m, d);

          // allocate ctrlnoise
          free(ctrlnoise);
          ctrlnoise = (mjtNum *)malloc(sizeof(mjtNum) * m->nu);
          mju_zero(ctrlnoise, m->nu);
        }
        else
        {
          sim.LoadMessageClear();
        }
      }

      if (sim.uiloadrequest.load())
      {
        sim.uiloadrequest.fetch_sub(1);
        sim.LoadMessage(sim.filename);
        mjModel *mnew = LoadModel(sim.filename, sim);
        mjData *dnew = nullptr;
        if (mnew)
          dnew = mj_makeData(mnew);
        if (dnew)
        {
          sim.Load(mnew, dnew, sim.filename);

          mj_deleteData(d);
          mj_deleteModel(m);

          m = mnew;
          d = dnew;
          mj_forward(m, d);

          // allocate ctrlnoise
          free(ctrlnoise);
          ctrlnoise = static_cast<mjtNum *>(malloc(sizeof(mjtNum) * m->nu));
          mju_zero(ctrlnoise, m->nu);
        }
        else
        {
          sim.LoadMessageClear();
        }
      }

      // sleep for 1 ms or yield, to let main thread run
      //  yield results in busy wait - which has better timing but kills battery life
      if (sim.run && sim.busywait)
      {
        std::this_thread::yield();
      }
      else
      {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }

      {
        // lock the sim mutex
        const std::unique_lock<std::recursive_mutex> lock(sim.mtx);

        // run only if model is present
        if (m)
        {
          // running
          if (sim.run)
          {
            bool stepped = false;

            // record cpu time at start of iteration
            const auto startCPU = mj::Simulate::Clock::now();

            // elapsed CPU and simulation time since last sync
            const auto elapsedCPU = startCPU - syncCPU;
            double elapsedSim = d->time - syncSim;

            // inject noise
            if (sim.ctrl_noise_std)
            {
              // convert rate and scale to discrete time (Ornstein–Uhlenbeck)
              mjtNum rate = mju_exp(-m->opt.timestep / mju_max(sim.ctrl_noise_rate, mjMINVAL));
              mjtNum scale = sim.ctrl_noise_std * mju_sqrt(1 - rate * rate);

              for (int i = 0; i < m->nu; i++)
              {
                // update noise
                ctrlnoise[i] = rate * ctrlnoise[i] + scale * mju_standardNormal(nullptr);

                // apply noise
                d->ctrl[i] = ctrlnoise[i];
              }
            }

            // requested slow-down factor
            double slowdown = 100 / sim.percentRealTime[sim.real_time_index];

            // misalignment condition: distance from target sim time is bigger than syncmisalign
            bool misaligned =
                mju_abs(Seconds(elapsedCPU).count() / slowdown - elapsedSim) > syncMisalign;

            // out-of-sync (for any reason): reset sync times, step
            if (elapsedSim < 0 || elapsedCPU.count() < 0 || syncCPU.time_since_epoch().count() == 0 ||
                misaligned || sim.speed_changed)
            {
              // re-sync
              syncCPU = startCPU;
              syncSim = d->time;
              sim.speed_changed = false;

              // run single step, let next iteration deal with timing
              mj_step(m, d);
              stepped = true;
            }

            // in-sync: step until ahead of cpu
            else
            {
              bool measured = false;
              mjtNum prevSim = d->time;

              double refreshTime = simRefreshFraction / sim.refresh_rate;

              // step while sim lags behind cpu and within refreshTime
              while (Seconds((d->time - syncSim) * slowdown) < mj::Simulate::Clock::now() - syncCPU &&
                     mj::Simulate::Clock::now() - startCPU < Seconds(refreshTime))
              {
                // measure slowdown before first step
                if (!measured && elapsedSim)
                {
                  sim.measured_slowdown =
                      std::chrono::duration<double>(elapsedCPU).count() / elapsedSim;
                  measured = true;
                }

                // elastic band on base link
                if (param::config.enable_elastic_band == 1)
                {
                  if (elastic_band.enable_)
                  {
                    std::vector<double> x = {d->qpos[0], d->qpos[1], d->qpos[2]};
                    std::vector<double> dx = {d->qvel[0], d->qvel[1], d->qvel[2]};

                    elastic_band.Advance(x, dx);

                    d->xfrc_applied[param::config.band_attached_link] = elastic_band.f_[0];
                    d->xfrc_applied[param::config.band_attached_link + 1] = elastic_band.f_[1];
                    d->xfrc_applied[param::config.band_attached_link + 2] = elastic_band.f_[2];
                  }
                }

                // call mj_step
                mj_step(m, d);
                stepped = true;

                // break if reset
                if (d->time < prevSim)
                {
                  break;
                }
              }
            }

            // save current state to history buffer
            if (stepped)
            {
              sim.AddToHistory();
              
              if (recording_enabled)
              {
                if (d->time - record_start_time <= record_duration)
                {
                  // 500Hz -> 100Hz : every 5 steps
                  if (record_step_counter % 5 == 0)
                  {
                    csv_logger.write(m, d);
                  }
                  record_step_counter++;
                }
                else
                {
                  recording_enabled = false;
                  csv_logger.close();  // 关闭CSV文件
                  std::string png_filename =
                      (std::filesystem::path(current_record_dir) / "joint_plot.png").string();
                  
                  std::cout << "[CSV] Recording finished (3s @100Hz)." << std::endl;
                  std::cout << "[CSV] File saved: " << current_csv_path << std::endl;
                  std::cout << "[CSV] Plot saved: " << png_filename << std::endl;
                  
                  // 使用正确的文件路径调用绘图函数
                  plot_joint_data(current_csv_path, png_filename);
                }
              }
            }
          }

          // paused
          else
          {
            // run mj_forward, to update rendering and joint sliders
            mj_forward(m, d);
            sim.speed_changed = true;
          }
        }
      } // release std::lock_guard<std::mutex>
    }
  }
} // namespace

//-------------------------------------- physics_thread --------------------------------------------

void PhysicsThread(mj::Simulate *sim, const char *filename)
{
  // request loadmodel if file given (otherwise drag-and-drop)
  if (filename != nullptr)
  {
    sim->LoadMessage(filename);
    m = LoadModel(filename, *sim);
    if (m)
      d = mj_makeData(m);
    if (d)
    {
      sim->Load(m, d, filename);
      mj_forward(m, d);

      // allocate ctrlnoise
      free(ctrlnoise);
      ctrlnoise = static_cast<mjtNum *>(malloc(sizeof(mjtNum) * m->nu));
      mju_zero(ctrlnoise, m->nu);
    }
    else
    {
      sim->LoadMessageClear();
    }
  }

  PhysicsLoop(*sim);

  // delete everything we allocated
  free(ctrlnoise);
  csv_logger.close();
  mj_deleteData(d);
  mj_deleteModel(m);

  exit(0);
}

void *UnitreeSdk2BridgeThread(void *arg)
{
  // Wait for mujoco data
  while (true)
  {
    if (d)
    {
      std::cout << "Mujoco data is prepared" << std::endl;
      break;
    }
    usleep(500000);
  }

  unitree::robot::ChannelFactory::Instance()->Init(param::config.domain_id, param::config.interface);


  int body_id = mj_name2id(m, mjOBJ_BODY, "torso_link");
  if (body_id < 0) {
    body_id = mj_name2id(m, mjOBJ_BODY, "base_link");
  }
  param::config.band_attached_link = 6 * body_id;
  
  std::unique_ptr<UnitreeSDK2BridgeBase> interface = nullptr;
  if (m->nu > NUM_MOTOR_IDL_GO) {
    interface = std::make_unique<G1Bridge>(m, d);
  } else {
    interface = std::make_unique<Go2Bridge>(m, d);
  }
  interface->start();
  
  while (true)
  {
    sleep(1);
  }
}
//------------------------------------------ main --------------------------------------------------

// machinery for replacing command line error by a macOS dialog box when running under Rosetta
#if defined(__APPLE__) && defined(__AVX__)
extern void DisplayErrorDialogBox(const char *title, const char *msg);
static const char *rosetta_error_msg = nullptr;
__attribute__((used, visibility("default"))) extern "C" void _mj_rosettaError(const char *msg)
{
  rosetta_error_msg = msg;
}
#endif

// user keyboard callback
void user_key_cb(GLFWwindow* window, int key, int scancode, int act, int mods) {
  if (act==GLFW_PRESS)
  {
    if(param::config.enable_elastic_band == 1) {
      if (key==GLFW_KEY_9) {
        elastic_band.enable_ = !elastic_band.enable_;
      } else if (key==GLFW_KEY_7 || key==GLFW_KEY_UP) {
        elastic_band.length_ -= 0.1;
      } else if (key==GLFW_KEY_8 || key==GLFW_KEY_DOWN) {
        elastic_band.length_ += 0.1;
      }
    }
    if(key==GLFW_KEY_BACKSPACE) {
      mj_resetData(m, d);
      mj_forward(m, d);
    }


    if (key == GLFW_KEY_C)
    {
      if (!recording_enabled)
      {
        record_start_time = d->time;
        record_step_counter = 0;
        
        // 生成本次记录目录名并创建日志目录
        current_record_name = get_record_dir_name();
        std::filesystem::path record_dir = std::filesystem::path("../logs") / current_record_name;
        std::error_code ec;
        std::filesystem::create_directories(record_dir, ec);
        if (ec) {
          std::cerr << "[CSV] Failed to create log directory: " << record_dir
                    << " error: " << ec.message() << std::endl;
          return;
        }
        current_record_dir = record_dir.string();
        
        // 构建完整的文件路径
        std::string csv_filename = (record_dir / "joint_data.csv").string();
        current_csv_path = csv_filename;
        
        // 打开CSV文件并写入表头
        csv_logger.open(csv_filename, m);
        recording_enabled = true;

        std::cout << "[CSV] Start recording: "
                  << current_record_name 
                  << " in folder: " << current_record_dir
                  << " to file: " << csv_filename << std::endl;
      }
    }
  
  }
}

// run event loop
int main(int argc, char **argv)
{

  // display an error if running on macOS under Rosetta 2
#if defined(__APPLE__) && defined(__AVX__)
  if (rosetta_error_msg)
  {
    DisplayErrorDialogBox("Rosetta 2 is not supported", rosetta_error_msg);
    std::exit(1);
  }
#endif

  // print version, check compatibility
  std::printf("MuJoCo version %s\n", mj_versionString());
  if (mjVERSION_HEADER != mj_version())
  {
    mju_error("Headers and library have different versions");
  }

  // scan for libraries in the plugin directory to load additional plugins
  scanPluginLibraries();

  mjvCamera cam;
  mjv_defaultCamera(&cam);

  mjvOption opt;
  mjv_defaultOption(&opt);

  mjvPerturb pert;
  mjv_defaultPerturb(&pert);

  // Load simulation configuration
  std::filesystem::path proj_dir = std::filesystem::path(getExecutableDir()).parent_path();
  param::config.load_from_yaml(proj_dir / "config.yaml");
  param::helper(argc, argv);
  if(param::config.robot_scene.is_relative()) {
    param::config.robot_scene = proj_dir.parent_path() / "unitree_robots" / param::config.robot / param::config.robot_scene;
  }

  // simulate object encapsulates the UI
  auto sim = std::make_unique<mj::Simulate>(
    std::make_unique<mj::GlfwAdapter>(),
    &cam, &opt, &pert, /* is_passive = */ false);

  std::thread unitree_thread(UnitreeSdk2BridgeThread, nullptr);

  // start physics thread
  std::thread physicsthreadhandle(&PhysicsThread, sim.get(), param::config.robot_scene.c_str());
  // start simulation UI loop (blocking call)
  glfwSetKeyCallback(static_cast<mj::GlfwAdapter*>(sim->platform_ui.get())->window_,user_key_cb);
  sim->RenderLoop();
  physicsthreadhandle.join();

  pthread_exit(NULL);
  return 0;
}
