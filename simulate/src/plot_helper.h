#pragma once
#include <cstdlib>
#include <iostream>

// plot_helper.h
inline void plot_joint_data(const std::string& csv,
                            const std::string& png)
{
  std::cout << "[PLOT] Generating joint plots..." << std::endl;
  std::cout << "[PLOT] CSV file: " << csv << std::endl;
  std::cout << "[PLOT] PNG file: " << png << std::endl;

  // 检查文件是否存在
  std::ifstream test_file(csv);
  if (!test_file.good()) {
    std::cerr << "[PLOT] Error: CSV file does not exist: " << csv << std::endl;
    return;
  }
  
  std::string cmd =
      "python3 ../src/plot_joint_data.py " + csv + " " + png;
  
  std::cout << "[PLOT] Running command: " << cmd << std::endl;
  
  int ret = system(cmd.c_str());
  if (ret != 0)
  {
    std::cerr << "[PLOT] Failed to run plot_joint_data.py, exit code: " << ret << std::endl;
  }
  else
  {
    std::cout << "[PLOT] Successfully generated plot: " << png << std::endl;
  }
}
