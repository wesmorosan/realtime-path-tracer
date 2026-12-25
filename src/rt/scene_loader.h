#pragma once
// Reads scenes on another thread, so the window keeps drawing the old one until the new one is ready.
#include "scene.h"
#include <memory>
#include <mutex>
#include <thread>

namespace rt {

class SceneLoader {
public:
    ~SceneLoader() { finish(); }
    void start(const std::string& path, const ImportOptions& options); // replaces a load that is still running
    void cancel();
    bool busy() const { return bool(job_); }
    std::string status() const; // what it is doing, for the user
    const std::string& path() const { return job_->path; }

    struct Result {
        std::string path, error; // error is empty when "data" is good
        ImportOptions options;
        SceneData data;
    };
    bool take(Result& r); // true once, when a load is over
    void finish();        // stops everything and waits, before the program ends

private:
    struct Job {
        std::string path;
        ImportOptions options;
        std::atomic<bool> cancel{false}, done{false};
        std::mutex lock;
        std::string status, error;
        SceneData data;
        std::thread thread;
    };
    void clean(bool wait);
    std::unique_ptr<Job> job_;
    std::vector<std::unique_ptr<Job>> old_; // cancelled, but still on their way out
};

// Asks for a file with the dialog of the system. Empty when nothing was chosen or there is no such dialog.
std::string askForFile();
bool hasFileDialog();
// The arguments of the program in UTF-8, so that files can have any name
std::vector<std::string> arguments(int argc, char** argv);

} // namespace rt
