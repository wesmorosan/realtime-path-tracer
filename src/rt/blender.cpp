// Finds an installed Blender and runs it in the background to convert scenes.

#include "blender.h"
#include "import_textures.h"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <thread>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <fcntl.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace rt {
namespace fs = std::filesystem;

// Looks in the usual folders around the working directory and the program.
std::string findFile(const std::string& name) {
    std::error_code e;
    std::vector<fs::path> roots;
    for (const char* p : {"", "src", "..", "../..", "../../..", "../../src"}) roots.push_back(p);
#ifdef _WIN32
    wchar_t exe[4096];
    DWORD n = GetModuleFileNameW(nullptr, exe, 4096);
    if (n > 0 && n < 4096)
        for (const char* p : {"", "..", "../..", "../../.."}) roots.push_back(fs::path(exe).parent_path() / p);
#endif
    for (const fs::path& p : roots)
        if (fs::exists(p / fs::u8path(name), e)) return (p / fs::u8path(name)).lexically_normal().generic_u8string();
    return "";
}

// Uses the given path first, then the BLENDER variable, then the usual install locations.
std::string findBlender(const std::string& wanted) {
    std::error_code e;
    if (wanted == "none") return "";
    if (!wanted.empty()) {
        if (!fs::is_regular_file(fs::u8path(wanted), e)) fail("There is no Blender at " + wanted);
        return wanted;
    }
    if (const char* v = std::getenv("BLENDER"))
        if (fs::is_regular_file(v, e)) return fs::path(v).u8string();
#ifdef _WIN32
    fs::path best;
    std::pair<int, int> newest{-1, -1};
    for (const char* var : {"ProgramFiles", "ProgramW6432", "ProgramFiles(x86)"}) {
        const char* base = std::getenv(var);
        if (!base) continue;
        for (fs::directory_iterator i(fs::path(base) / "Blender Foundation", e), end; !e && i != end; i.increment(e)) {
            std::string name = i->path().filename().u8string(); // "Blender 4.1"
            std::pair<int, int> v{0, 0};
            sscanf(name.c_str(), "Blender %d.%d", &v.first, &v.second);
            if (v > newest && fs::is_regular_file(i->path() / "blender.exe")) {
                newest = v;
                best = i->path() / "blender.exe";
            }
        }
    }
    if (!best.empty()) return best.u8string();
    const char* exe = "blender.exe";
    const char separator = ';';
#else
    const char* exe = "blender";
    const char separator = ':';
#endif
    std::string path = std::getenv("PATH") ? std::getenv("PATH") : "";
    for (size_t a = 0; a < path.size();) {
        size_t b = std::min(path.find(separator, a), path.size());
        fs::path p = fs::path(path.substr(a, b - a)) / exe;
        if (b > a && fs::is_regular_file(p, e)) return p.u8string();
        a = b + 1;
    }
    return "";
}

// Runs a program without a window and writes what it says to "log". Returns its exit code, or -1 when cancelled.
static int run(const std::vector<std::string>& args, const fs::path& log, const std::atomic<bool>* cancel) {
#ifdef _WIN32
    std::wstring line;
    for (const std::string& a : args) { // quoting rules of CommandLineToArgvW
        if (!line.empty()) line += L' ';
        line += L'"';
        size_t slashes = 0;
        for (wchar_t c : fs::u8path(a).wstring()) {
            if (c == L'"') line.append(slashes + 1, L'\\');
            slashes = c == L'\\' ? slashes + 1 : 0;
            line += c;
        }
        line.append(slashes, L'\\');
        line += L'"';
    }
    SECURITY_ATTRIBUTES sa{sizeof sa, nullptr, TRUE};
    HANDLE out = CreateFileW(log.c_str(), GENERIC_WRITE, FILE_SHARE_READ, &sa, CREATE_ALWAYS, 0, nullptr);
    STARTUPINFOW si{};
    si.cb = sizeof si;
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = si.hStdError = out;
    PROCESS_INFORMATION pi{};
    BOOL ok = CreateProcessW(fs::u8path(args[0]).c_str(), &line[0], nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr,
                             nullptr, &si, &pi);
    if (out != INVALID_HANDLE_VALUE) CloseHandle(out);
    if (!ok) fail("Blender could not be started");
    DWORD code = 0;
    bool stopped = false;
    while (WaitForSingleObject(pi.hProcess, 100) == WAIT_TIMEOUT)
        if (cancel && *cancel && !stopped) {
            TerminateProcess(pi.hProcess, 1);
            stopped = true;
        }
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return stopped ? -1 : int(code);
#else
    pid_t child = fork();
    if (child < 0) fail("Blender could not be started");
    if (!child) {
        int out = open(log.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
        dup2(out, 1);
        dup2(out, 2);
        std::vector<char*> a;
        for (const std::string& x : args) a.push_back(const_cast<char*>(x.c_str()));
        a.push_back(nullptr);
        execv(a[0], a.data());
        _exit(127);
    }
    int status = 0;
    bool stopped = false;
    while (waitpid(child, &status, WNOHANG) == 0) {
        if (cancel && *cancel && !stopped) {
            kill(child, SIGKILL);
            stopped = true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    return stopped ? -1 : WIFEXITED(status) ? WEXITSTATUS(status) : 1;
#endif
}

// Conversions can be large, so those of files that were not converted again for two weeks go. Only names that were made
// here: 16 digits, then the ending
static void tidy(const fs::path& folder) {
    std::error_code e;
    const auto old = fs::file_time_type::clock::now() - std::chrono::hours(24 * 14);
    std::vector<fs::path> gone;
    for (fs::directory_iterator i(folder, e), end; !e && i != end; i.increment(e)) {
        const std::string n = i->path().filename().u8string();
        const auto written = i->last_write_time(e);
        if (!e && written < old && n.size() > 16 && n[16] == '.' && i->is_regular_file(e) &&
            n.find_first_not_of("0123456789abcdef") == 16)
            gone.push_back(i->path());
        e.clear();
    }
    for (const fs::path& p : gone) fs::remove(p, e);
}

// Converts the scene, or returns an earlier result that is still current.
std::string convertWithBlender(const std::string& path, const ImportOptions& o) {
    std::string blender = findBlender(o.blender);
    if (blender.empty())
        fail("This kind of file needs Blender, which was not found. Install it from blender.org, or name it with "
             "--blender <blender.exe>");
    std::string script = findFile("tools/blender/to_glb.py");
    if (script.empty()) fail("tools/blender/to_glb.py is missing");
    std::error_code e;
    fs::path in = fs::absolute(fs::u8path(path)), made = fs::u8path(script);
    // FNV-1a over everything that decides the result
    uint64_t h = 14695981039346656037ull;
    std::string key = in.u8string() + "|" + std::to_string(fs::file_size(in, e)) + "|" +
                      std::to_string(fs::last_write_time(in, e).time_since_epoch().count()) + "|" + blender + "|" +
                      std::to_string(fs::last_write_time(made, e).time_since_epoch().count());
    for (unsigned char c : key) h = (h ^ c) * 1099511628211ull;
    char name[32];
    snprintf(name, sizeof name, "%016llx", static_cast<unsigned long long>(h));
    fs::path folder = fs::temp_directory_path() / "rtrt-scenes";
    fs::create_directories(folder, e);
    fs::path glb = folder / (std::string(name) + ".glb"), part = folder / (std::string(name) + ".part.glb"),
             log = folder / (std::string(name) + ".log");
    if (fs::is_regular_file(glb, e)) {
        fs::last_write_time(glb, fs::file_time_type::clock::now(), e); // still in use
        fs::path sky = glb;
        sky += ".sky";
        fs::last_write_time(sky, fs::file_time_type::clock::now(), e);
        return glb.u8string();
    }
    tidy(folder);
    if (o.progress) o.progress("Converting with Blender");
    // Scripts stored inside the file stay switched off
    int code = run({blender, "--background", "--factory-startup", "--disable-autoexec", "--python-exit-code", "3",
                    "--python", fs::absolute(made).u8string(), "--", in.u8string(), part.u8string()},
                   log, o.cancel);
    if (code != 0) {
        fs::remove(part, e);
        fs::remove(fs::path(part) += ".sky", e);
    }
    if (code == -1) fail("Cancelled");
    if (code != 0 || !fs::is_regular_file(part, e)) {
        std::vector<uint8_t> t = readFile(log.u8string());
        std::string text(t.begin(), t.end()), why;
        size_t at = text.rfind("RTRT: ");
        if (at != std::string::npos) why = text.substr(at + 6, text.find_first_of("\r\n", at) - at - 6);
        fail("Blender could not convert the file" + (why.empty() ? "" : ": " + why) + " (log: " + log.u8string() + ")");
    }
    fs::path sky = part, finalSky = glb;
    sky += ".sky";
    finalSky += ".sky";
    if (fs::exists(sky, e)) fs::rename(sky, finalSky, e);
    fs::rename(part, glb);
    return glb.u8string();
}

} // namespace rt
