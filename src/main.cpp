// Program entry point. The single-file image loader is compiled here as well.

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#include "rt/viewer.h"

int main(int argc, char** argv) { return rt::runViewer(argc, argv); }
