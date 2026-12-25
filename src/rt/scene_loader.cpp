// Loading in the background, the file dialog, and program arguments in UTF-8.

#include "scene_loader.h"
#include <algorithm>
#include <filesystem>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <commdlg.h>
#include <shellapi.h>
#endif

namespace rt {

// Starts reading a scene. A load that is still running is cancelled first.
void SceneLoader::start(const std::string& path, const ImportOptions& options) {
    cancel();
    clean(false);
    job_ = std::make_unique<Job>();
    Job* j = job_.get();
    j->path = path;
    j->options = options;
    j->options.cancel = &j->cancel;
    j->options.progress = [j](const std::string& s) {
        std::lock_guard<std::mutex> hold(j->lock);
        j->status = s;
    };
    j->thread = std::thread([j] {
        try {
            j->data = readScene(j->path, j->options);
        } catch (const std::bad_alloc&) {
            j->error = "There is not enough memory for this scene";
        } catch (const std::exception& e) {
            j->error = e.what();
            if (j->error.empty()) j->error = "The file could not be read";
        }
        j->done = true;
    });
}

// Asks the current load to stop, without waiting for it.
void SceneLoader::cancel() {
    if (!job_) return;
    job_->cancel = true;
    old_.push_back(std::move(job_)); // a library in the middle of a file cannot be interrupted, only ignored
}

// Current step, safe to call from the drawing thread.
std::string SceneLoader::status() const {
    if (!job_) return "";
    std::lock_guard<std::mutex> hold(job_->lock);
    return job_->status;
}

// Hands over a finished scene or its error message.
bool SceneLoader::take(Result& r) {
    clean(false);
    if (!job_ || !job_->done) return false;
    job_->thread.join();
    r.path = job_->path;
    r.error = job_->error;
    r.options = job_->options;
    r.options.cancel = nullptr; // both point into the job
    r.options.progress = nullptr;
    r.data = std::move(job_->data);
    job_.reset();
    return true;
}

// Joins the threads of cancelled loads. With "wait" set, also those that still run.
void SceneLoader::clean(bool wait) {
    for (auto& j : old_)
        if (wait || j->done) {
            j->thread.join();
            j.reset();
        }
    old_.erase(std::remove(old_.begin(), old_.end(), nullptr), old_.end());
}
void SceneLoader::finish() {
    cancel();
    clean(true);
}

#ifdef _WIN32
bool hasFileDialog() { return true; }
std::string askForFile() {
    static const wchar_t filter[] =
        L"3D scenes\0*.glb;*.gltf;*.fbx;*.obj;*.blend;*.usd;*.usda;*.usdc;*.usdz;*.abc;*.dae;*.stl;*.ply;*.3ds;*.3mf;"
        L"*.x3d;*.off;*.ase;*.ifc;*.lwo;*.rts\0All files\0*.*\0";
    std::vector<wchar_t> name(32768, 0);
    OPENFILENAMEW o{};
    o.lStructSize = sizeof o;
    o.hwndOwner = GetActiveWindow();
    o.lpstrFilter = filter;
    o.lpstrFile = name.data();
    o.nMaxFile = DWORD(name.size());
    o.lpstrTitle = L"Open a scene";
    o.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_HIDEREADONLY | OFN_NOCHANGEDIR | OFN_EXPLORER;
    return GetOpenFileNameW(&o) ? std::filesystem::path(name.data()).u8string() : "";
}
std::vector<std::string> arguments(int argc, char** argv) {
    std::vector<std::string> list;
    int n = 0;
    if (wchar_t** w = CommandLineToArgvW(GetCommandLineW(), &n)) {
        if (n == argc)
            for (int i = 0; i < n; i++) {
                int bytes = WideCharToMultiByte(CP_UTF8, 0, w[i], -1, nullptr, 0, nullptr, nullptr);
                std::string s(size_t(std::max(bytes, 1)), 0);
                WideCharToMultiByte(CP_UTF8, 0, w[i], -1, &s[0], bytes, nullptr, nullptr);
                s.pop_back();
                list.push_back(s);
            }
        LocalFree(w);
    }
    if (list.empty()) list.assign(argv, argv + argc);
    return list;
}
#else
bool hasFileDialog() { return false; }
std::string askForFile() { return ""; }
std::vector<std::string> arguments(int argc, char** argv) { return {argv, argv + argc}; }
#endif

} // namespace rt
