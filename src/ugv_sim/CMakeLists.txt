cmake_minimum_required(VERSION 3.8)
project(ugv_sim)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)

install(DIRECTORY
  urdf worlds launch config
  DESTINATION share/${PROJECT_NAME}
)

install(PROGRAMS
  ugv_sim/ugv_agent_node.py
  DESTINATION lib/${PROJECT_NAME}
)

ament_python_install_package(ugv_sim)
ament_package()
