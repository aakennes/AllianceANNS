#include "build/build_disk_options.hpp"
#include <exception>
#include <iostream>

int main(int argc, char **argv)
{
  try {
    benchmark::DiskBuildOptions options;
    if (!options.ParseAndValidate(argc, argv)) return 1;
    return benchmark::RunDiskBuild(options);
  } catch (const std::exception& error) {
    std::cerr << "ERROR: " << error.what() << "\n";
    return 1;
  }
}
