#include <iostream>
#include <thread>
#include <vector>
#include <atomic>
#include <chrono>
#include <cmath>
#include <getopt.h>
#include <fstream>
#include <memory>
#include <sstream>
#include <iomanip>
#include <algorithm>
#include <utility>
#include <string>
#include <mutex>
#include <unordered_map>
#include <cstdlib>
#include <cstring>
#include <cctype>
#include <dirent.h>
#include <unistd.h>
#include <sys/ioctl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <errno.h>

#ifdef ENABLE_CUDA
#include "gpu_worker.h"
#endif

#ifdef ENABLE_VULKAN
#include "amd_vulkan_worker.h"
#endif

class CpuMonitor {
private:
    long prevIdle = 0;
    long prevTotal = 0;
    int cpuCount;
    
public:
    CpuMonitor( int numCpus ) : cpuCount( numCpus ) {};
    
    // Returns CPU load as "number of busy threads" (like load average)
    double getCpuLoad() {
        std::ifstream statFile( "/proc/stat" );
        if ( !statFile.is_open() ) return 0.0;
        
        std::string line;
        std::getline( statFile, line );
        std::istringstream iss( line );
        
        std::string cpu;
        long user, nice, system, idle, iowait, irq, softirq, steal;
        iss >> cpu >> user >> nice >> system >> idle >> iowait >> irq >> softirq >> steal;
        
        long total = user + nice + system + idle + iowait + irq + softirq + steal;
        long totalIdle = idle + iowait;
        
        long diffIdle = totalIdle - prevIdle;
        long diffTotal = total - prevTotal;
        
        double utilization = 0.0;
        if ( diffTotal > 0 ) {
            utilization = static_cast<double>( diffTotal - diffIdle ) / diffTotal;
        };
        
        prevIdle = totalIdle;
        prevTotal = total;
        
        // Convert to "threads worth of load" (0.0 to cpuCount)
        return utilization * cpuCount;
    };
};

inline double cToF( double c ) {
    return c * 9.0 / 5.0 + 32.0;
}

inline std::string formatTemp( double c ) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision( 1 ) << c << "°C (" << cToF( c ) << "°F)";
    return oss.str();
}

// Default electricity rate used when no settings file / --kwh override is present.
constexpr double DEFAULT_COST_PER_KWH = 0.11977;

inline std::string busyworkSettingsPath() {
    const char* home = std::getenv( "HOME" );
    if ( home && home[0] != '\0' ) {
        return std::string( home ) + "/.config/busywork.json";
    };
    return "busywork.json";
}

// Minimal JSON reader for { "cost_per_kwh": N } without a JSON library.
inline bool parseCostPerKwhJson( const std::string& text, double& costOut ) {
    const std::string key = "\"cost_per_kwh\"";
    const std::size_t keyPos = text.find( key );
    if ( keyPos == std::string::npos ) return false;
    const std::size_t colon = text.find( ':', keyPos + key.size() );
    if ( colon == std::string::npos ) return false;
    try {
        std::size_t parsed = 0;
        const double value = std::stod( text.substr( colon + 1 ), &parsed );
        if ( !std::isfinite( value ) || value < 0.0 ) return false;
        costOut = value;
        return true;
    } catch ( ... ) {
        return false;
    };
}

inline bool loadCostPerKwhFromSettings( double& costOut ) {
    // Prefer local ./busywork.json, then ~/.config/busywork.json.
    const std::string paths[] = { "busywork.json", busyworkSettingsPath() };
    for ( const std::string& path : paths ) {
        std::ifstream in( path );
        if ( !in.is_open() ) continue;
        std::ostringstream buf;
        buf << in.rdbuf();
        if ( parseCostPerKwhJson( buf.str(), costOut ) ) return true;
    };
    return false;
}

inline bool saveCostPerKwhToSettings( double cost ) {
    const std::string path = busyworkSettingsPath();
    // Ensure ~/.config exists when writing the default location.
    if ( path.size() > 14 && path.compare( path.size() - 14, 14, "busywork.json" ) == 0 ) {
        const std::string dir = path.substr( 0, path.size() - 15 );
        if ( !dir.empty() ) {
            if ( ::mkdir( dir.c_str(), 0755 ) != 0 && errno != EEXIST ) {
                // keep going; open() will report failure if needed
            };
        };
    };
    std::ofstream out( path, std::ios::trunc );
    if ( !out.is_open() ) return false;
    out << std::fixed << std::setprecision( 8 );
    out << "{\n  \"cost_per_kwh\": " << cost << "\n}\n";
    return out.good();
}

struct GoalInput {
    double value = -1.0;
    bool isPercent = false;
};

GoalInput parseGoalInput( const char* optionName, const char* argument, bool allowPercentOvercommit = false ) {
    const std::string input( argument ? argument : "" );
    try {
        std::size_t parsed = 0;
        const double value = std::stod( input, &parsed );
        const bool isPercent = parsed + 1 == input.size() && input[parsed] == '%';
        if ( parsed != input.size() && !isPercent ) {
            throw std::invalid_argument( "unexpected suffix" );
        };
        if ( !std::isfinite( value ) || value < 0.0 || ( isPercent && value > 100.0 && !allowPercentOvercommit ) ) {
            throw std::out_of_range( "value is outside the supported range" );
        };
        return { value, isPercent };
    } catch ( const std::exception& ) {
        const std::string range = allowPercentOvercommit ? "a non-negative number or percentage." : "a non-negative number or a percentage from 0% to 100%.";
        throw std::invalid_argument( std::string( "Invalid value for " ) + optionName + ": " + input + ". Use " + range );
    };
}

inline bool supportsAnsiRedraw() {
    if ( !isatty( STDOUT_FILENO ) ) return false;
    const char* term = std::getenv( "TERM" );
    if ( !term || std::strlen( term ) == 0 || std::strcmp( term, "dumb" ) == 0 ) return false;
    return true;
}

struct TerminalSize {
    int rows = 0;
    int cols = 0;
};

inline TerminalSize getTerminalSize() {
    TerminalSize sz;
    struct winsize ws{};
    if ( ioctl( STDOUT_FILENO, TIOCGWINSZ, &ws ) == 0 ) {
        sz.rows = static_cast<int>( ws.ws_row );
        sz.cols = static_cast<int>( ws.ws_col );
    };
    if ( sz.cols <= 0 ) {
        if ( const char* colsEnv = std::getenv( "COLUMNS" ) ) {
            sz.cols = std::atoi( colsEnv );
        };
    };
    if ( sz.rows <= 0 ) {
        if ( const char* linesEnv = std::getenv( "LINES" ) ) {
            sz.rows = std::atoi( linesEnv );
        };
    };
    return sz;
}

inline void appendWrappedLines( const std::string& line, int maxCols, std::vector<std::string>& outLines ) {
    if ( maxCols <= 0 ) {
        outLines.push_back( line );
        return;
    };

    std::vector<std::string> cps;
    cps.reserve( line.size() );
    for ( std::size_t i = 0; i < line.size(); ) {
        unsigned char c = static_cast<unsigned char>( line[i] );
        std::size_t len = 1;
        if ( ( c & 0x80 ) == 0 ) len = 1;
        else if ( ( c & 0xE0 ) == 0xC0 ) len = 2;
        else if ( ( c & 0xF0 ) == 0xE0 ) len = 3;
        else if ( ( c & 0xF8 ) == 0xF0 ) len = 4;
        if ( i + len > line.size() ) len = line.size() - i;
        cps.push_back( line.substr( i, len ) );
        i += len;
    };

    if ( static_cast<int>( cps.size() ) <= maxCols ) {
        outLines.push_back( line );
        return;
    };

    std::size_t pos = 0;
    int indentCols = 0;
    while ( pos < cps.size() ) {
        int avail = maxCols - indentCols;
        if ( avail < 1 ) {
            indentCols = 0;
            avail = maxCols;
        };

        std::size_t rem = cps.size() - pos;
        std::size_t endPos = pos + rem;
        std::size_t nextPos = cps.size();

        if ( static_cast<int>( rem ) > avail ) {
            std::size_t limit = pos + static_cast<std::size_t>( avail );
            std::size_t split = limit;
            std::size_t minSplit = pos + static_cast<std::size_t>( avail / 2 );
            while ( split > minSplit && cps[split] != " " ) {
                --split;
            };
            if ( split > minSplit && cps[split] == " " ) {
                if ( split >= pos + 2 && cps[split - 1] == "|" && cps[split - 2] == " " ) {
                    split -= 2;
                };
                endPos = split;
                nextPos = split;
                while ( nextPos < cps.size() && cps[nextPos] == " " ) {
                    ++nextPos;
                };
            } else {
                endPos = limit;
                nextPos = limit;
            };
        };

        std::string chunk( static_cast<std::size_t>( indentCols ), ' ' );
        for ( std::size_t k = pos; k < endPos; ++k ) {
            chunk += cps[k];
        };
        outLines.push_back( std::move( chunk ) );

        pos = nextPos;
        indentCols = ( maxCols > 8 ) ? 4 : 0;
    };
}

struct EnergyMetrics {
    double cpuPower = 0.0;
    bool cpuPowerEstimated = false;
    double cpuTemp = 0.0;
    
    double gpuPower = 0.0;
    double gpuTemp = 0.0;
    
    std::vector<double> amdGpuPowers;
    std::vector<bool> amdGpuPowersEstimated;
    std::vector<double> amdGpuTemps;
    
    double totalPowerWatts = 0.0;
    double totalHeatBtuPerHour = 0.0;
    
    double cpuHeatPerWatt = 0.0;
    double cpuEfficiencyScore = 0.0;
    
    double gpuHeatPerWatt = 0.0;
    double gpuEfficiencyScore = 0.0;
    
    double amdHeatPerWatt = 0.0;
    double amdEfficiencyScore = 0.0;
    
    double heatPerWattThermal = 1.0; // 1.0 W_heat / W_elec
    double thermodynamicHeatPerWattBtu = 3.412142; // BTU/Wh
    double overallEfficiencyScore = 0.0;
    
    double totalJoules = 0.0;
    double totalBtu = 0.0;
    double totalKwh = 0.0;
    double totalCost = 0.0;
    double costPerKwh = 0.0;
};

class EnergyMonitor {
public:
    struct VulkanDeviceSpec {
        std::string vendorName;
        std::string pciBdf;
        bool isIntegrated = false;
        bool isIntel = false;
        bool isAmd = false;
    };

private:
    struct VulkanDeviceSensors {
        VulkanDeviceSpec spec;
        std::string drmCardName;
        std::string drmCardPath;
        std::string hwmonPath;
        std::string busyPercentPath;
        std::string actFreqPath;
        std::string maxFreqPath;
        std::string idleResidencyPath;
        std::string raplEnergyPath;

        // State for cumulative hardware counters
        long long prevHwmonEnergyUj = -1;
        std::chrono::steady_clock::time_point prevHwmonEnergyTime;

        long long prevRaplUj = -1;
        std::chrono::steady_clock::time_point prevRaplSampleTime;

        bool fdinfoPrimed = false;
        std::chrono::steady_clock::time_point prevFdinfoTime;
        std::unordered_map<unsigned long long, unsigned long long> prevClientEngineNs;
        std::unordered_map<unsigned long long, std::pair<unsigned long long, unsigned long long>> prevClientXeCycles;

        long long prevIdleResidencyMs = -1;
        std::chrono::steady_clock::time_point prevIdleResidencyTime;
    };

    std::string cpuTempHwmonPath;
    std::string cpuPackageRaplPath;
    std::string cpuCoreRaplPath;
    std::string intelUncoreRaplPath;
    std::string cpuRaplPath;
    std::vector<std::string> amdHwmonPaths;
    std::vector<VulkanDeviceSensors> vulkanSensors;
    
    long long prevRaplEnergyUj = -1;
    std::chrono::steady_clock::time_point prevRaplTime;
    
    double accumulatedJoules = 0.0;
    std::chrono::steady_clock::time_point prevSampleTime;
    bool hasPrevSampleTime = false;
    double costPerKwh = 0.0;
    
    static std::string trimString( const std::string& s ) {
        std::size_t start = s.find_first_not_of( " \t\r\n" );
        if ( start == std::string::npos ) return "";
        std::size_t end = s.find_last_not_of( " \t\r\n" );
        return s.substr( start, end - start + 1 );
    }

    static bool equalsIgnoreCase( const std::string& a, const std::string& b ) {
        if ( a.size() != b.size() ) return false;
        for ( std::size_t i = 0; i < a.size(); ++i ) {
            if ( std::tolower( static_cast<unsigned char>( a[i] ) ) !=
                 std::tolower( static_cast<unsigned char>( b[i] ) ) ) {
                return false;
            }
        }
        return true;
    }

    std::string readFileFirstLine( const std::string& path ) {
        std::ifstream file( path );
        if ( !file.is_open() ) return "";
        std::string line;
        std::getline( file, line );
        return trimString( line );
    }

    bool fileReadableNonEmpty( const std::string& path ) {
        return !readFileFirstLine( path ).empty();
    }

    std::string firstExistingFile( const std::vector<std::string>& candidates ) {
        for ( const auto& path : candidates ) {
            if ( fileReadableNonEmpty( path ) ) return path;
        }
        return "";
    }

    std::string findFirstSubHwmon( const std::string& hwmonContainerDir ) {
        DIR* dir = ::opendir( hwmonContainerDir.c_str() );
        if ( !dir ) return "";
        std::string found;
        while ( struct dirent* ent = ::readdir( dir ) ) {
            if ( std::strncmp( ent->d_name, "hwmon", 5 ) == 0 ) {
                found = hwmonContainerDir + "/" + ent->d_name;
                break;
            }
        }
        ::closedir( dir );
        return found;
    }

    void discoverHwmonSensors() {
        for ( int i = 0; i < 64; ++i ) {
            std::string basePath = "/sys/class/hwmon/hwmon" + std::to_string( i );
            std::string name = readFileFirstLine( basePath + "/name" );
            if ( name.empty() ) continue;
            
            if ( cpuTempHwmonPath.empty() && 
                 ( name == "k10temp" || name == "coretemp" || name == "zenpower" || name == "cpu_thermal" ) ) {
                if ( fileReadableNonEmpty( basePath + "/temp1_input" ) ) {
                    cpuTempHwmonPath = basePath + "/temp1_input";
                }
            }
            
            if ( name == "amdgpu" ) {
                amdHwmonPaths.push_back( basePath );
            }
        }
        
        if ( fileReadableNonEmpty( "/sys/class/powercap/intel-rapl:0/energy_uj" ) ) {
            cpuPackageRaplPath = "/sys/class/powercap/intel-rapl:0/energy_uj";
            cpuRaplPath = cpuPackageRaplPath;
        }
        for ( int sub = 0; sub < 8; ++sub ) {
            std::string subDir = "/sys/class/powercap/intel-rapl:0:" + std::to_string( sub );
            std::string domainName = readFileFirstLine( subDir + "/name" );
            if ( domainName.empty() ) continue;
            std::string energyPath = subDir + "/energy_uj";
            if ( !fileReadableNonEmpty( energyPath ) ) continue;
            if ( domainName == "core" && cpuCoreRaplPath.empty() ) {
                cpuCoreRaplPath = energyPath;
            } else if ( domainName == "uncore" && intelUncoreRaplPath.empty() ) {
                intelUncoreRaplPath = energyPath;
            }
        }
    }

    double sampleCounterWatts( const std::string& energyUjPath,
                               long long& prevEnergyUj,
                               std::chrono::steady_clock::time_point& prevTime,
                               bool& ok ) {
        ok = false;
        if ( energyUjPath.empty() ) return 0.0;
        std::string val = readFileFirstLine( energyUjPath );
        if ( val.empty() ) return 0.0;
        try {
            long long energyUj = std::stoll( val );
            auto now = std::chrono::steady_clock::now();
            if ( prevEnergyUj >= 0 ) {
                double deltaSec = std::chrono::duration<double>( now - prevTime ).count();
                if ( deltaSec > 0.1 ) {
                    long long diffUj = energyUj - prevEnergyUj;
                    if ( diffUj >= 0 ) {
                        prevEnergyUj = energyUj;
                        prevTime = now;
                        ok = true;
                        return ( diffUj / 1000000.0 ) / deltaSec;
                    }
                    // Counter wrapped around; re-seed baseline
                    prevEnergyUj = energyUj;
                    prevTime = now;
                }
            } else {
                prevEnergyUj = energyUj;
                prevTime = now;
            }
        } catch ( ... ) {}
        return 0.0;
    }

    double sampleDrmFdinfoUtilizationPercent( VulkanDeviceSensors& sensor ) {
        DIR* procDir = ::opendir( "/proc" );
        if ( !procDir ) return -1.0;

        auto now = std::chrono::steady_clock::now();
        std::unordered_map<unsigned long long, unsigned long long> currentEngineNs;
        std::unordered_map<unsigned long long, std::pair<unsigned long long, unsigned long long>> currentXeCycles;

        while ( struct dirent* pEnt = ::readdir( procDir ) ) {
            if ( pEnt->d_name[0] < '0' || pEnt->d_name[0] > '9' ) continue;
            std::string pidStr( pEnt->d_name );
            std::string fdDirPath = "/proc/" + pidStr + "/fd";
            DIR* fdDir = ::opendir( fdDirPath.c_str() );
            if ( !fdDir ) continue;

            while ( struct dirent* fEnt = ::readdir( fdDir ) ) {
                if ( fEnt->d_name[0] == '.' ) continue;
                char linkBuf[256];
                std::string fdLink = fdDirPath + "/" + fEnt->d_name;
                ssize_t linkLen = ::readlink( fdLink.c_str(), linkBuf, sizeof( linkBuf ) - 1 );
                if ( linkLen <= 0 ) continue;
                linkBuf[linkLen] = '\0';
                if ( std::strncmp( linkBuf, "/dev/dri/", 9 ) != 0 ) continue;

                std::ifstream fdi( "/proc/" + pidStr + "/fdinfo/" + fEnt->d_name );
                if ( !fdi.is_open() ) continue;

                std::string line;
                std::string pdev;
                std::string driver;
                unsigned long long clientId = 0;
                bool hasClient = false;
                bool hasEngineNs = false;
                unsigned long long renderNs = 0;
                unsigned long long computeNs = 0;
                unsigned long long xeCycles = 0;
                unsigned long long xeTotalCycles = 0;

                while ( std::getline( fdi, line ) ) {
                    if ( line.compare( 0, 9, "drm-pdev:" ) == 0 ) {
                        pdev = trimString( line.substr( 9 ) );
                    } else if ( line.compare( 0, 11, "drm-driver:" ) == 0 ) {
                        driver = trimString( line.substr( 11 ) );
                    } else if ( line.compare( 0, 14, "drm-client-id:" ) == 0 ) {
                        clientId = std::strtoull( line.c_str() + 14, nullptr, 10 );
                        hasClient = true;
                    } else if ( line.compare( 0, 18, "drm-engine-render:" ) == 0 ) {
                        renderNs = std::max( renderNs, std::strtoull( line.c_str() + 18, nullptr, 10 ) );
                        hasEngineNs = true;
                    } else if ( line.compare( 0, 19, "drm-engine-compute:" ) == 0 ||
                                line.compare( 0, 15, "drm-engine-ccs:" ) == 0 ||
                                line.compare( 0, 15, "drm-engine-gfx:" ) == 0 ) {
                        std::size_t colon = line.find( ':' );
                        if ( colon != std::string::npos ) {
                            computeNs += std::strtoull( line.c_str() + colon + 1, nullptr, 10 );
                            hasEngineNs = true;
                        }
                    } else if ( line.compare( 0, 15, "drm-cycles-rcs:" ) == 0 ||
                                line.compare( 0, 15, "drm-cycles-ccs:" ) == 0 ) {
                        std::size_t colon = line.find( ':' );
                        if ( colon != std::string::npos ) {
                            xeCycles = std::max( xeCycles, std::strtoull( line.c_str() + colon + 1, nullptr, 10 ) );
                        }
                    } else if ( line.compare( 0, 21, "drm-total-cycles-rcs:" ) == 0 ||
                                line.compare( 0, 21, "drm-total-cycles-ccs:" ) == 0 ) {
                        std::size_t colon = line.find( ':' );
                        if ( colon != std::string::npos ) {
                            xeTotalCycles = std::max( xeTotalCycles, std::strtoull( line.c_str() + colon + 1, nullptr, 10 ) );
                        }
                    }
                }

                if ( !hasClient ) continue;
                bool deviceMatches = false;
                if ( !sensor.spec.pciBdf.empty() && !pdev.empty() ) {
                    deviceMatches = equalsIgnoreCase( pdev, sensor.spec.pciBdf );
                } else if ( sensor.spec.isIntel ) {
                    deviceMatches = ( driver == "i915" || driver == "xe" );
                } else if ( sensor.spec.isAmd ) {
                    deviceMatches = ( driver == "amdgpu" );
                }
                if ( !deviceMatches ) continue;

                if ( hasEngineNs ) {
                    unsigned long long busyNs = renderNs + computeNs;
                    auto it = currentEngineNs.find( clientId );
                    if ( it == currentEngineNs.end() || busyNs > it->second ) {
                        currentEngineNs[clientId] = busyNs;
                    }
                } else if ( xeTotalCycles > 0 ) {
                    currentXeCycles[clientId] = { xeCycles, xeTotalCycles };
                }
            }
            ::closedir( fdDir );
        }
        ::closedir( procDir );

        if ( currentEngineNs.empty() && currentXeCycles.empty() ) {
            return -1.0;
        }

        if ( !sensor.fdinfoPrimed ) {
            sensor.fdinfoPrimed = true;
            sensor.prevFdinfoTime = now;
            sensor.prevClientEngineNs = std::move( currentEngineNs );
            sensor.prevClientXeCycles = std::move( currentXeCycles );
            return -1.0;
        }

        double wallNs = std::chrono::duration<double, std::nano>( now - sensor.prevFdinfoTime ).count();
        if ( wallNs <= 1e6 ) {
            return -1.0;
        }

        double busyPct = -1.0;
        if ( !currentEngineNs.empty() ) {
            unsigned long long deltaNs = 0;
            for ( const auto& kv : currentEngineNs ) {
                auto prevIt = sensor.prevClientEngineNs.find( kv.first );
                if ( prevIt != sensor.prevClientEngineNs.end() ) {
                    if ( kv.second >= prevIt->second ) {
                        deltaNs += ( kv.second - prevIt->second );
                    }
                } else if ( static_cast<double>( kv.second ) <= wallNs ) {
                    // Newly opened DRM client during this sampling window
                    deltaNs += kv.second;
                }
            }
            busyPct = std::clamp( ( static_cast<double>( deltaNs ) / wallNs ) * 100.0, 0.0, 100.0 );
        } else if ( !currentXeCycles.empty() ) {
            unsigned long long deltaActive = 0;
            unsigned long long maxTotalDelta = 0;
            for ( const auto& kv : currentXeCycles ) {
                auto prevIt = sensor.prevClientXeCycles.find( kv.first );
                if ( prevIt != sensor.prevClientXeCycles.end() &&
                     kv.second.first >= prevIt->second.first &&
                     kv.second.second > prevIt->second.second ) {
                    deltaActive += ( kv.second.first - prevIt->second.first );
                    maxTotalDelta = std::max( maxTotalDelta, kv.second.second - prevIt->second.second );
                }
            }
            if ( maxTotalDelta > 0 ) {
                busyPct = std::clamp( ( static_cast<double>( deltaActive ) / static_cast<double>( maxTotalDelta ) ) * 100.0, 0.0, 100.0 );
            }
        }

        sensor.prevFdinfoTime = now;
        sensor.prevClientEngineNs = std::move( currentEngineNs );
        sensor.prevClientXeCycles = std::move( currentXeCycles );
        return busyPct;
    }

    double sampleIdleResidencyUtilizationPercent( VulkanDeviceSensors& sensor ) {
        if ( sensor.idleResidencyPath.empty() ) return -1.0;
        std::string val = readFileFirstLine( sensor.idleResidencyPath );
        if ( val.empty() ) return -1.0;
        try {
            long long idleMs = std::stoll( val );
            auto now = std::chrono::steady_clock::now();
            if ( sensor.prevIdleResidencyMs >= 0 ) {
                double wallMs = std::chrono::duration<double, std::milli>( now - sensor.prevIdleResidencyTime ).count();
                if ( wallMs > 50.0 && idleMs >= sensor.prevIdleResidencyMs ) {
                    double deltaIdleMs = static_cast<double>( idleMs - sensor.prevIdleResidencyMs );
                    sensor.prevIdleResidencyMs = idleMs;
                    sensor.prevIdleResidencyTime = now;
                    return std::clamp( ( 1.0 - ( deltaIdleMs / wallMs ) ) * 100.0, 0.0, 100.0 );
                }
            }
            sensor.prevIdleResidencyMs = idleMs;
            sensor.prevIdleResidencyTime = now;
        } catch ( ... ) {}
        return -1.0;
    }

public:
    EnergyMonitor() {
        discoverHwmonSensors();
    }
    
    void setCostPerKwh( double cost ) {
        costPerKwh = cost;
    }

    void registerVulkanDevices( const std::vector<VulkanDeviceSpec>& specs ) {
        vulkanSensors.clear();
        size_t amdFallbackIdx = 0;
        bool usesIntelUncoreRapl = false;

        for ( const auto& spec : specs ) {
            VulkanDeviceSensors sensor;
            sensor.spec = spec;

            // Match /sys/class/drm/cardN by PCI BDF (or vendor ID fallback)
            for ( int cardIdx = 0; cardIdx < 16; ++cardIdx ) {
                std::string cardName = "card" + std::to_string( cardIdx );
                std::string cardPath = "/sys/class/drm/" + cardName;
                std::ifstream uevent( cardPath + "/device/uevent" );
                if ( !uevent.is_open() ) continue;

                std::string line;
                std::string slotBdf;
                while ( std::getline( uevent, line ) ) {
                    if ( line.compare( 0, 14, "PCI_SLOT_NAME=" ) == 0 ) {
                        slotBdf = trimString( line.substr( 14 ) );
                    }
                }

                bool matched = false;
                if ( !spec.pciBdf.empty() && !slotBdf.empty() ) {
                    matched = equalsIgnoreCase( spec.pciBdf, slotBdf );
                } else {
                    std::string vendorHex = readFileFirstLine( cardPath + "/device/vendor" );
                    if ( spec.isIntel && equalsIgnoreCase( vendorHex, "0x8086" ) ) matched = true;
                    else if ( spec.isAmd && equalsIgnoreCase( vendorHex, "0x1002" ) ) matched = true;
                }

                if ( matched ) {
                    sensor.drmCardName = cardName;
                    sensor.drmCardPath = cardPath;
                    break;
                }
            }

            if ( !sensor.drmCardPath.empty() ) {
                sensor.hwmonPath = findFirstSubHwmon( sensor.drmCardPath + "/device/hwmon" );
                if ( fileReadableNonEmpty( sensor.drmCardPath + "/device/gpu_busy_percent" ) ) {
                    sensor.busyPercentPath = sensor.drmCardPath + "/device/gpu_busy_percent";
                }
                if ( spec.isIntel ) {
                    sensor.actFreqPath = firstExistingFile( {
                        sensor.drmCardPath + "/gt/gt0/rps_act_freq_mhz",
                        sensor.drmCardPath + "/gt_act_freq_mhz",
                        sensor.drmCardPath + "/device/tile0/gt0/freq0/act_freq"
                    } );
                    sensor.maxFreqPath = firstExistingFile( {
                        sensor.drmCardPath + "/gt/gt0/rps_RP0_freq_mhz",
                        sensor.drmCardPath + "/gt_RP0_freq_mhz",
                        sensor.drmCardPath + "/device/tile0/gt0/freq0/max_freq"
                    } );
                    sensor.idleResidencyPath = firstExistingFile( {
                        sensor.drmCardPath + "/gt/gt0/rc6_residency_ms",
                        sensor.drmCardPath + "/power/rc6_residency_ms",
                        sensor.drmCardPath + "/device/tile0/gt0/gtidle/idle_residency_ms"
                    } );
                }
            }

            if ( sensor.hwmonPath.empty() && spec.isAmd && amdFallbackIdx < amdHwmonPaths.size() ) {
                sensor.hwmonPath = amdHwmonPaths[amdFallbackIdx++];
                if ( sensor.busyPercentPath.empty() &&
                     fileReadableNonEmpty( sensor.hwmonPath + "/device/gpu_busy_percent" ) ) {
                    sensor.busyPercentPath = sensor.hwmonPath + "/device/gpu_busy_percent";
                }
            }

            if ( spec.isIntel && spec.isIntegrated && !intelUncoreRaplPath.empty() ) {
                sensor.raplEnergyPath = intelUncoreRaplPath;
                usesIntelUncoreRapl = true;
            }

            vulkanSensors.push_back( std::move( sensor ) );
        }

        // Avoid double-counting package RAPL power when both CPU core and Intel iGPU uncore RAPL are active
        if ( usesIntelUncoreRapl && !cpuCoreRaplPath.empty() ) {
            cpuRaplPath = cpuCoreRaplPath;
        } else {
            cpuRaplPath = cpuPackageRaplPath;
        }
    }

    std::string getVulkanDrmCardName( size_t index ) const {
        if ( index >= vulkanSensors.size() ) return "";
        return vulkanSensors[index].drmCardName;
    }

    bool usesSubstepBusyPolling( size_t index ) const {
        return index < vulkanSensors.size() && !vulkanSensors[index].busyPercentPath.empty();
    }

    void primeVulkanUtilization() {
        for ( auto& sensor : vulkanSensors ) {
            if ( sensor.busyPercentPath.empty() ) {
                ( void )sampleDrmFdinfoUtilizationPercent( sensor );
                ( void )sampleIdleResidencyUtilizationPercent( sensor );
            }
            if ( !sensor.raplEnergyPath.empty() ) {
                bool ok = false;
                ( void )sampleCounterWatts( sensor.raplEnergyPath, sensor.prevRaplUj, sensor.prevRaplSampleTime, ok );
            }
            if ( !sensor.hwmonPath.empty() && fileReadableNonEmpty( sensor.hwmonPath + "/energy1_input" ) ) {
                bool ok = false;
                ( void )sampleCounterWatts( sensor.hwmonPath + "/energy1_input", sensor.prevHwmonEnergyUj, sensor.prevHwmonEnergyTime, ok );
            }
        }
    }
    
    double sampleCpuTemperature() {
        if ( cpuTempHwmonPath.empty() ) return 0.0;
        std::string val = readFileFirstLine( cpuTempHwmonPath );
        if ( val.empty() ) return 0.0;
        try {
            return std::stod( val ) / 1000.0;
        } catch ( ... ) {
            return 0.0;
        }
    }
    
    double sampleCpuPower( double currentCpuLoad, int cpuCount, bool& isEstimated ) {
        if ( !cpuRaplPath.empty() ) {
            std::string val = readFileFirstLine( cpuRaplPath );
            if ( !val.empty() ) {
                try {
                    long long energyUj = std::stoll( val );
                    auto now = std::chrono::steady_clock::now();
                    if ( prevRaplEnergyUj >= 0 ) {
                        double deltaSec = std::chrono::duration<double>( now - prevRaplTime ).count();
                        if ( deltaSec > 0.1 ) {
                            long long diffUj = energyUj - prevRaplEnergyUj;
                            if ( diffUj >= 0 ) {
                                double watts = ( diffUj / 1000000.0 ) / deltaSec;
                                prevRaplEnergyUj = energyUj;
                                prevRaplTime = now;
                                isEstimated = false;
                                return watts;
                            }
                        }
                    } else {
                        prevRaplEnergyUj = energyUj;
                        prevRaplTime = now;
                    }
                } catch ( ... ) {}
            }
        }
        
        isEstimated = true;
        double baseIdleWatts = 25.0;
        double maxWatts = std::max( 65.0, cpuCount * 4.5 );
        double loadRatio = ( cpuCount > 0 ) ? ( currentCpuLoad / cpuCount ) : 0.0;
        if ( loadRatio < 0.0 ) loadRatio = 0.0;
        if ( loadRatio > 1.0 ) loadRatio = 1.0;
        return baseIdleWatts + ( maxWatts - baseIdleWatts ) * loadRatio;
    }
    
    void sampleVulkanGpu( size_t index, double busyFraction, double& powerWatts, bool& powerEstimated, double& tempC ) {
        powerWatts = 0.0;
        powerEstimated = false;
        tempC = 0.0;

        if ( index >= vulkanSensors.size() ) {
            powerEstimated = true;
            powerWatts = 10.0 + std::clamp( busyFraction, 0.0, 1.0 ) * 25.0;
            return;
        }

        auto& sensor = vulkanSensors[index];
        if ( !sensor.hwmonPath.empty() ) {
            std::string pStr = readFileFirstLine( sensor.hwmonPath + "/power1_input" );
            if ( pStr.empty() ) {
                pStr = readFileFirstLine( sensor.hwmonPath + "/power1_average" );
            }
            if ( !pStr.empty() ) {
                try {
                    powerWatts = std::stod( pStr ) / 1000000.0;
                } catch ( ... ) {}
            } else {
                bool energyOk = false;
                double eWatts = sampleCounterWatts( sensor.hwmonPath + "/energy1_input",
                                                    sensor.prevHwmonEnergyUj,
                                                    sensor.prevHwmonEnergyTime,
                                                    energyOk );
                if ( energyOk ) {
                    powerWatts = eWatts;
                }
            }

            std::string tStr = readFileFirstLine( sensor.hwmonPath + "/temp1_input" );
            if ( tStr.empty() ) {
                tStr = readFileFirstLine( sensor.hwmonPath + "/temp2_input" );
            }
            if ( !tStr.empty() ) {
                try {
                    tempC = std::stod( tStr ) / 1000.0;
                } catch ( ... ) {}
            }
        }

        if ( powerWatts <= 0.001 && !sensor.raplEnergyPath.empty() ) {
            bool raplOk = false;
            double raplWatts = sampleCounterWatts( sensor.raplEnergyPath,
                                                   sensor.prevRaplUj,
                                                   sensor.prevRaplSampleTime,
                                                   raplOk );
            if ( raplOk && raplWatts > 0.001 ) {
                powerWatts = raplWatts;
            }
        }

        if ( tempC <= 0.0 && sensor.spec.isIntegrated ) {
            // Integrated GPUs share the CPU package silicon die temperature
            tempC = sampleCpuTemperature();
        }

        if ( powerWatts <= 0.001 ) {
            powerEstimated = true;
            double clampedBusy = std::clamp( busyFraction, 0.0, 1.0 );
            if ( sensor.spec.isIntel && sensor.spec.isIntegrated ) {
                double freqRatio = 0.35 + 0.65 * clampedBusy;
                if ( !sensor.actFreqPath.empty() && !sensor.maxFreqPath.empty() ) {
                    try {
                        double actMhz = std::stod( readFileFirstLine( sensor.actFreqPath ) );
                        double maxMhz = std::stod( readFileFirstLine( sensor.maxFreqPath ) );
                        if ( maxMhz > 0.0 && actMhz > 0.0 ) {
                            freqRatio = std::clamp( actMhz / maxMhz, 0.15, 1.0 );
                        }
                    } catch ( ... ) {}
                }
                // Typical laptop Intel GT iGPU envelope (~1.0 W idle plane to ~15.0 W full GT turbo)
                powerWatts = 1.0 + clampedBusy * ( 0.35 + 0.65 * freqRatio * freqRatio ) * 14.0;
            } else {
                powerWatts = 10.0 + clampedBusy * 25.0;
            }
        }
    }

    double sampleAmdGpuUtilizationPercent( size_t index ) {
        if ( index >= vulkanSensors.size() ) return -1.0;
        auto& sensor = vulkanSensors[index];
        if ( !sensor.busyPercentPath.empty() ) {
            std::string bStr = readFileFirstLine( sensor.busyPercentPath );
            if ( !bStr.empty() ) {
                try {
                    return std::clamp( std::stod( bStr ), 0.0, 100.0 );
                } catch ( ... ) {}
            }
        }

        double fdPct = sampleDrmFdinfoUtilizationPercent( sensor );
        if ( fdPct >= 0.0 ) return fdPct;

        return sampleIdleResidencyUtilizationPercent( sensor );
    }
    
    EnergyMetrics calculateMetrics( double currentCpu, double targetCpu, int cpuCount,
                                   bool gpuAvailable, double gpuLoad, double targetGpu,
                                   const std::vector<std::pair<std::string, double>>& amdWorkersInfo,
                                   double targetAmdDuty = 0.90 ) {
        EnergyMetrics m;
        auto now = std::chrono::steady_clock::now();
        double deltaSec = 5.0;
        if ( hasPrevSampleTime ) {
            deltaSec = std::chrono::duration<double>( now - prevSampleTime ).count();
            if ( deltaSec <= 0.0 ) deltaSec = 5.0;
        } else {
            hasPrevSampleTime = true;
        }
        prevSampleTime = now;
        
        // CPU
        m.cpuTemp = sampleCpuTemperature();
        m.cpuPower = sampleCpuPower( currentCpu, cpuCount, m.cpuPowerEstimated );
        m.totalPowerWatts += m.cpuPower;
        
        if ( m.cpuPower > 0.0 ) {
            m.cpuHeatPerWatt = currentCpu / m.cpuPower;
        }
        if ( targetCpu > 0.0 ) {
            m.cpuEfficiencyScore = std::min( 100.0, std::max( 0.0, ( currentCpu / targetCpu ) * 100.0 ) );
        } else {
            m.cpuEfficiencyScore = 100.0;
        }
        
        // NVIDIA GPU
        if ( gpuAvailable ) {
#ifdef ENABLE_CUDA
            m.gpuPower = queryGpuPowerWatts();
            m.gpuTemp = queryGpuTemperature();
            m.totalPowerWatts += m.gpuPower;
            
            if ( m.gpuPower > 0.0 ) {
                m.gpuHeatPerWatt = gpuLoad / m.gpuPower;
            }
            double refTarget = ( targetGpu > 0.0 ) ? targetGpu : 1.0;
            m.gpuEfficiencyScore = std::min( 100.0, std::max( 0.0, ( gpuLoad / refTarget ) * 100.0 ) );
#else
            ( void )gpuLoad;
            ( void )targetGpu;
#endif
        } else {
            ( void )gpuLoad;
            ( void )targetGpu;
        }
        
        // Vulkan Compute GPUs (AMD / Intel)
        double totalAmdDuty = 0.0;
        double totalAmdPower = 0.0;
        for ( size_t i = 0; i < amdWorkersInfo.size(); ++i ) {
            double pWatts = 0.0;
            bool pEstimated = false;
            double tDeg = 0.0;
            sampleVulkanGpu( i, amdWorkersInfo[i].second, pWatts, pEstimated, tDeg );
            
            m.amdGpuPowers.push_back( pWatts );
            m.amdGpuPowersEstimated.push_back( pEstimated );
            m.amdGpuTemps.push_back( tDeg );
            m.totalPowerWatts += pWatts;
            
            totalAmdPower += pWatts;
            totalAmdDuty += amdWorkersInfo[i].second;
        }
        
        if ( !amdWorkersInfo.empty() ) {
            if ( totalAmdPower > 0.0 ) {
                m.amdHeatPerWatt = totalAmdDuty / totalAmdPower;
            }
            double avgDuty = totalAmdDuty / amdWorkersInfo.size();
            double refAmdTarget = ( targetAmdDuty > 0.0 ) ? targetAmdDuty : 0.90;
            m.amdEfficiencyScore = std::min( 100.0, std::max( 0.0, ( avgDuty / refAmdTarget ) * 100.0 ) );
        }
        
        m.totalHeatBtuPerHour = m.totalPowerWatts * 3.412142;
        
        double weightedScoreSum = 0.0;
        double totalWeights = 0.0;
        
        if ( m.cpuPower > 0.0 ) {
            weightedScoreSum += m.cpuEfficiencyScore * m.cpuPower;
            totalWeights += m.cpuPower;
        }
        if ( gpuAvailable && m.gpuPower > 0.0 ) {
            weightedScoreSum += m.gpuEfficiencyScore * m.gpuPower;
            totalWeights += m.gpuPower;
        }
        if ( !amdWorkersInfo.empty() && totalAmdPower > 0.0 ) {
            weightedScoreSum += m.amdEfficiencyScore * totalAmdPower;
            totalWeights += totalAmdPower;
        }
        
        if ( totalWeights > 0.0 ) {
            m.overallEfficiencyScore = weightedScoreSum / totalWeights;
        } else {
            m.overallEfficiencyScore = 100.0;
        }
        
        accumulatedJoules += m.totalPowerWatts * deltaSec;
        m.totalJoules = accumulatedJoules;
        m.totalBtu = accumulatedJoules * 0.000947817;
        m.totalKwh = accumulatedJoules / 3600000.0;
        m.costPerKwh = costPerKwh;
        m.totalCost = m.totalKwh * costPerKwh;
        
        return m;
    }
};

class BusyWork {
private:
    std::atomic<bool> running{ true };
    std::atomic<double> cpuGoal;
    std::atomic<double> gpuGoal;
    std::vector<std::thread> cpuThreads;
    std::vector<std::unique_ptr<std::atomic<bool>>> cpuThreadStates;
    std::thread monitorThread;
    std::vector<std::thread> gpuThreads;
    std::atomic<double> gpuDutyCycle{ 0.90 };

#ifdef ENABLE_VULKAN
    struct AmdGpuWorker {
        explicit AmdGpuWorker( AmdVulkanDevice selectedDevice, double targetPct, double initialDuty )
            : device( std::move( selectedDevice ) ), goalPercent( targetPct ), dutyCycle( initialDuty ) {};
        AmdVulkanDevice device;
        std::atomic<bool> active{ false };
        std::atomic<double> goalPercent{ 90.0 };
        std::atomic<double> dutyCycle{ 0.90 };
        std::atomic<double> loadPercent{ -1.0 };
    };
    std::vector<std::thread> amdGpuThreads;
    std::vector<AmdVulkanDevice> amdGpuDevices;
    std::vector<std::unique_ptr<AmdGpuWorker>> amdGpuWorkers;
    double vulkanGoalOverridePercent = -1.0;
    double amdGoalOverridePercent = -1.0;
    double intelGoalOverridePercent = -1.0;
    bool amdGpuEnabled = false;
    bool intelGpuEnabled = false;

    double targetPercentForDevice( const AmdVulkanDevice& device ) const {
        if ( device.vendor == VulkanGpuVendor::AMD && amdGoalOverridePercent >= 0.0 ) {
            return amdGoalOverridePercent;
        }
        if ( device.vendor == VulkanGpuVendor::Intel && intelGoalOverridePercent >= 0.0 ) {
            return intelGoalOverridePercent;
        }
        if ( vulkanGoalOverridePercent >= 0.0 ) {
            return vulkanGoalOverridePercent;
        }
        return 90.0;
    }

    std::string vulkanMetricPrefix() const {
        bool hasAmd = false;
        bool hasIntel = false;
        bool hasOther = false;
        for ( const auto& device : amdGpuDevices ) {
            if ( device.vendor == VulkanGpuVendor::AMD ) hasAmd = true;
            else if ( device.vendor == VulkanGpuVendor::Intel ) hasIntel = true;
            else hasOther = true;
        }
        if ( hasIntel && !hasAmd && !hasOther ) return "Intel GPU";
        if ( hasAmd && !hasIntel && !hasOther ) return "AMD GPU";
        return "Vulkan GPU";
    }
#endif
    
    int cpuCount;
    int gpuThreadCount;
    int gpuCoreCount;
    bool gpuAvailable;
    CpuMonitor cpuMonitor;
    EnergyMonitor energyMonitor;
    double maxTempCap = 90.0;
    double costPerKwh = 0.0;
    bool inPlaceRedraw = false;
    int prevCursorUp = -1;
    std::mutex outputMutex;
    
    // CPU intensive work (lower nice priority so GPU feeder threads and desktop UI never stall)
    void cpuWork( int threadId, std::atomic<bool>* active ) {
        ( void )threadId;
        setpriority( PRIO_PROCESS, static_cast<id_t>( syscall( SYS_gettid ) ), 10 );
        double result = 0.0;
        while ( running ) {
            if ( *active ) {
                // Perform mathematical operations to generate heat
                for ( int i = 0; i < 100000; ++i ) {
                    result += std::sin( i ) * std::cos( i );
                    result = std::sqrt( std::abs( result ) );
                };
                volatile double sink = result;
                ( void )sink;
            } else {
                std::this_thread::sleep_for( std::chrono::milliseconds( 10 ) );
            };
        };
    };
    
    // Monitor and adjust workload
    void monitor() {
        std::this_thread::sleep_for( std::chrono::seconds( 1 ) );
        cpuMonitor.getCpuLoad();  // Prime the monitor
        energyMonitor.primeVulkanUtilization();
        
        while ( running ) {
#ifdef ENABLE_VULKAN
            std::vector<double> amdBusySums( amdGpuWorkers.size(), 0.0 );
            std::vector<int> amdBusyCounts( amdGpuWorkers.size(), 0 );
#endif
            for ( int step = 0; step < 50 && running; ++step ) {
                std::this_thread::sleep_for( std::chrono::milliseconds( 100 ) );
#ifdef ENABLE_VULKAN
                for ( size_t i = 0; i < amdGpuWorkers.size(); ++i ) {
                    if ( !amdGpuWorkers[i]->active.load() || !energyMonitor.usesSubstepBusyPolling( i ) ) continue;
                    double pct = energyMonitor.sampleAmdGpuUtilizationPercent( i );
                    if ( pct >= 0.0 ) {
                        amdBusySums[i] += pct;
                        amdBusyCounts[i]++;
                    };
                };
#endif
            };
            if ( !running ) break;
            
            double currentCpuLoad = cpuMonitor.getCpuLoad();
            double targetCpuLoad = cpuGoal.load();
            
            // Count active CPU threads
            int activeCount = 0;
            for ( const auto& state : cpuThreadStates ) {
                if ( *state ) activeCount++;
            };
            
            // Adjust CPU thread activity (goal is in "threads worth")
            // Hysteresis of 0.5 threads
            if ( currentCpuLoad < ( targetCpuLoad - 0.5 ) ) {
                // Need more heat - activate a thread
                if ( activeCount < static_cast<int>( cpuThreadStates.size() ) ) {
                    for ( auto& state : cpuThreadStates ) {
                        if ( !( *state ) ) {
                            *state = true;
                            activeCount++;
                            break;
                        };
                    };
                };
            } else if ( currentCpuLoad > ( targetCpuLoad + 0.5 ) ) {
                // Too much heat - deactivate a thread
                if ( activeCount > 0 ) {
                    for ( auto& state : cpuThreadStates ) {
                        if ( *state ) {
                            *state = false;
                            activeCount--;
                            break;
                        };
                    };
                };
            };
            
            // GPU adjustment if available
            double gpuLoad = 0.0;
            if ( gpuAvailable ) {
#ifdef ENABLE_CUDA
                gpuLoad = getGpuLoad();
                double targetGpuLoad = gpuGoal.load();
                double gpuHysteresis = std::max( 0.5, gpuCoreCount * 0.02 );
                double duty = gpuDutyCycle.load();
                
                if ( gpuLoad < ( targetGpuLoad - gpuHysteresis ) ) {
                    duty += 0.03;
                } else if ( gpuLoad > ( targetGpuLoad + gpuHysteresis ) ) {
                    duty -= 0.03;
                };
                
                duty = std::clamp( duty, 0.0, 1.0 );
                gpuDutyCycle.store( duty );
#endif
            };
            
            std::vector<std::pair<std::string, double>> amdInfo;
            double amdTargetFraction = 0.90;
#ifdef ENABLE_VULKAN
            double targetSumPct = 0.0;
            for ( size_t i = 0; i < amdGpuWorkers.size(); ++i ) {
                auto& worker = amdGpuWorkers[i];
                double targetAmdPct = worker->goalPercent.load();
                targetSumPct += targetAmdPct;
                double busyPct = ( i < amdBusyCounts.size() && amdBusyCounts[i] > 0 )
                    ? ( amdBusySums[i] / amdBusyCounts[i] )
                    : energyMonitor.sampleAmdGpuUtilizationPercent( i );
                worker->loadPercent.store( busyPct );
                if ( worker->active && busyPct >= 0.0 ) {
                    double duty = worker->dutyCycle.load();
                    double errPct = targetAmdPct - busyPct;
                    if ( std::abs( errPct ) > 1.5 ) {
                        double stepDelta = std::clamp( errPct * 0.0035, -0.04, 0.04 );
                        duty = std::clamp( duty + stepDelta, 0.02, 1.0 );
                        worker->dutyCycle.store( duty );
                    };
                    amdInfo.emplace_back( worker->device.name, busyPct / 100.0 );
                } else {
                    amdInfo.emplace_back( worker->device.name, worker->active ? worker->dutyCycle.load() : 0.0 );
                };
            };
            if ( !amdGpuWorkers.empty() ) {
                amdTargetFraction = std::clamp( ( targetSumPct / amdGpuWorkers.size() ) / 100.0, 0.0, 1.0 );
            };
#endif

            double targetGpu = gpuAvailable ? gpuGoal.load() : 0.0;
            EnergyMetrics metrics = energyMonitor.calculateMetrics(
                currentCpuLoad, targetCpuLoad, cpuCount,
                gpuAvailable, gpuLoad, targetGpu,
                amdInfo,
                amdTargetFraction
            );
            
            printStatus( currentCpuLoad, targetCpuLoad, activeCount, gpuLoad, metrics );
        };
    };
    
    void printStatus( double currentCpu, double targetCpu, int activeCpuThreads, double gpuLoad, const EnergyMetrics& metrics ) {
        std::ostringstream oss;
        oss << "[Status]\n";
        oss << "  CPU Load: " << std::fixed << std::setprecision(1) << currentCpu
            << " / Goal: " << targetCpu << " threads"
            << " | Active Workers: " << activeCpuThreads << "/" << cpuThreadStates.size();
        if ( metrics.cpuTemp > 0.0 ) {
            oss << " | Temp: " << formatTemp( metrics.cpuTemp );
        };
        oss << " | Power: " << metrics.cpuPower << " W"
            << ( metrics.cpuPowerEstimated ? " (est.)" : "" ) << "\n";
        
        if ( gpuAvailable ) {
            oss << "  GPU Load: " << gpuLoad << " SMs / Goal: " << gpuGoal.load() << " SMs"
                << " | Duty Cycle: " << std::setprecision(2) << gpuDutyCycle.load();
            if ( metrics.gpuTemp > 0.0 ) {
                oss << " | Temp: " << formatTemp( metrics.gpuTemp );
            };
            oss << " | Power: " << std::setprecision(1) << metrics.gpuPower << " W\n";
        };

#ifdef ENABLE_VULKAN
        for ( size_t i = 0; i < amdGpuWorkers.size(); ++i ) {
            const auto& worker = amdGpuWorkers[i];
            double loadPct = worker->loadPercent.load();
            const std::string vendorPrefix = worker->device.vendorName.empty() ? "Vulkan" : worker->device.vendorName;
            oss << "  " << vendorPrefix << " Vulkan GPU: " << worker->device.name;
            if ( loadPct >= 0.0 ) {
                oss << " | Load: " << std::setprecision(1) << loadPct << "% / Goal: " << worker->goalPercent.load() << "%";
            } else {
                oss << " | Active: " << ( worker->active ? "Yes" : "No" );
            };
            oss << " | Duty Cycle: " << std::setprecision(2) << worker->dutyCycle.load();
            if ( i < metrics.amdGpuTemps.size() && metrics.amdGpuTemps[i] > 0.0 ) {
                oss << " | Temp: " << formatTemp( metrics.amdGpuTemps[i] );
            };
            if ( i < metrics.amdGpuPowers.size() && metrics.amdGpuPowers[i] > 0.0 ) {
                oss << " | Power: " << std::setprecision(1) << metrics.amdGpuPowers[i] << " W";
                if ( i < metrics.amdGpuPowersEstimated.size() && metrics.amdGpuPowersEstimated[i] ) {
                    oss << " (est.)";
                }
            };
            oss << "\n";
        };
#endif
        
        // Check for thermal cap warnings
        std::vector<std::string> thermalWarnings;
        if ( metrics.cpuTemp >= maxTempCap ) {
            thermalWarnings.push_back( "CPU temperature " + formatTemp( metrics.cpuTemp ) + " exceeded cap (" + formatTemp( maxTempCap ) + ")" );
        };
        if ( gpuAvailable && metrics.gpuTemp >= maxTempCap ) {
            thermalWarnings.push_back( "NVIDIA GPU temperature " + formatTemp( metrics.gpuTemp ) + " exceeded cap (" + formatTemp( maxTempCap ) + ")" );
        };
#ifdef ENABLE_VULKAN
        for ( size_t i = 0; i < amdGpuWorkers.size(); ++i ) {
            if ( i < metrics.amdGpuTemps.size() && metrics.amdGpuTemps[i] >= maxTempCap ) {
                const std::string vendorPrefix = amdGpuWorkers[i]->device.vendorName.empty() ? "Vulkan" : amdGpuWorkers[i]->device.vendorName;
                thermalWarnings.push_back( vendorPrefix + " GPU (" + amdGpuWorkers[i]->device.name + ") temperature " + formatTemp( metrics.amdGpuTemps[i] ) + " exceeded cap (" + formatTemp( maxTempCap ) + ")" );
            };
        };
#endif

        if ( !thermalWarnings.empty() ) {
            oss << "  >>> [THERMAL WARNING] Hardware temperature cap exceeded! <<<\n";
            for ( const auto& warn : thermalWarnings ) {
                oss << "  >>> [WARNING] " << warn << "!\n";
            };
        };

        oss << "  [Energy Efficiency & Heat Metrics]\n";
        oss << "    Total Thermal Power: " << std::setprecision(1) << metrics.totalPowerWatts << " W"
            << " (" << metrics.totalHeatBtuPerHour << " BTU/h heat output)\n";
        
        oss << "    CPU Heat/Watt: " << std::setprecision(3) << metrics.cpuHeatPerWatt << " threads/W"
            << " | Efficiency Score: " << std::setprecision(1) << metrics.cpuEfficiencyScore << "/100\n";
        
        if ( gpuAvailable ) {
            oss << "    GPU Heat/Watt: " << std::setprecision(2) << metrics.gpuHeatPerWatt << " SMs/W"
                << " | Efficiency Score: " << std::setprecision(1) << metrics.gpuEfficiencyScore << "/100\n";
        };

#ifdef ENABLE_VULKAN
        if ( !amdGpuWorkers.empty() && metrics.amdHeatPerWatt > 0.0 ) {
            oss << "    " << vulkanMetricPrefix() << " Heat/Watt: " << std::setprecision(3) << metrics.amdHeatPerWatt << " duty/W"
                << " | Efficiency Score: " << std::setprecision(1) << metrics.amdEfficiencyScore << "/100\n";
        };
#endif

        oss << "    Thermodynamic Heat-per-Watt: 3.412 BTU/Wh (1.000 W_heat/W_elec)"
            << " | Overall Heating Score: " << std::setprecision(1) << metrics.overallEfficiencyScore << "/100\n";
        oss << "    Heater Benchmark Comparisons (3.412 BTU/Wh thermal conversion):\n";
        oss << "      - vs. Resistive Electric Space Heater: 100.0% parity (3.412 BTU/Wh)\n";
        oss << "      - vs. Standard Gas Furnace (80% AFUE):  125.0% on-site eff. (vs. 2.730 BTU/Wh-eq)\n";
        oss << "      - vs. High-Eff Condensing Gas (96%):    104.2% on-site eff. (vs. 3.276 BTU/Wh-eq)\n";
        oss << "      - vs. Air-Source Heat Pump (COP 3.0):    33.3% heat moved (vs. 10.236 BTU/Wh)\n";
        oss << "    Cumulative Heat Delivered: " << std::setprecision(1) << metrics.totalJoules / 1000.0 << " kJ"
            << " (" << metrics.totalBtu << " BTU / " << std::setprecision(4) << metrics.totalKwh << " kWh)"
            << " | Cum. Cost: $" << std::fixed << std::setprecision(6) << metrics.totalCost
            << " (" << std::setprecision(6) << metrics.totalKwh << " kWh × $" << std::setprecision(5) << costPerKwh << "/kWh)\n";
        
        oss << "---\n";

        std::lock_guard<std::mutex> lock( outputMutex );
        if ( !running ) return;

        if ( !inPlaceRedraw ) {
            std::cout << oss.str() << std::flush;
            return;
        };

        oss << "Press Enter to stop...";
        const std::string raw = oss.str();

        TerminalSize term = getTerminalSize();
        int maxCols = ( term.cols > 1 ) ? ( term.cols - 1 ) : 0;

        std::vector<std::string> physicalLines;
        std::size_t startPos = 0;
        while ( startPos <= raw.size() ) {
            std::size_t nlPos = raw.find( '\n', startPos );
            if ( nlPos == std::string::npos ) {
                appendWrappedLines( raw.substr( startPos ), maxCols, physicalLines );
                break;
            };
            appendWrappedLines( raw.substr( startPos, nlPos - startPos ), maxCols, physicalLines );
            startPos = nlPos + 1;
            if ( startPos == raw.size() ) break;
        };

        if ( term.rows >= 2 && static_cast<int>( physicalLines.size() ) > term.rows ) {
            std::string promptLine = physicalLines.back();
            physicalLines.resize( static_cast<std::size_t>( term.rows - 1 ) );
            physicalLines.push_back( std::move( promptLine ) );
        };

        std::ostringstream ansiOut;
        ansiOut << "\r";
        if ( prevCursorUp > 0 ) {
            ansiOut << "\033[" << prevCursorUp << "A";
        };

        for ( std::size_t i = 0; i < physicalLines.size(); ++i ) {
            ansiOut << physicalLines[i] << "\033[K";
            if ( i + 1 < physicalLines.size() ) {
                ansiOut << "\n";
            };
        };
        ansiOut << "\033[J";
        prevCursorUp = static_cast<int>( physicalLines.size() ) - 1;

        std::cout << ansiOut.str() << std::flush;
    };
    
#ifdef ENABLE_CUDA
    void gpuWorker( int threadId ) {
        ( void )threadId;
        GpuContext* ctx = initGpu();
        if ( !ctx ) {
            std::cerr << "Failed to initialize GPU for thread " << threadId << std::endl;
            return;
        };
        
        const int blockSize = 256;
        const int gridSize = 1024;
        const int iterations = 25000;
        double idleDebtUs = 0.0;
        
        while ( running ) {
            double duty = gpuDutyCycle.load();
            
            if ( duty > 0.01 ) {
                auto t0 = std::chrono::steady_clock::now();
                launchGpuKernel( ctx, gridSize, blockSize, iterations );
                double workUs = std::chrono::duration<double, std::micro>( std::chrono::steady_clock::now() - t0 ).count();
                
                if ( duty < 1.0 ) {
                    double desiredIdleUs = ( workUs * ( 1.0 - duty ) / duty ) - idleDebtUs;
                    if ( desiredIdleUs >= 250.0 ) {
                        auto sleepStart = std::chrono::steady_clock::now();
                        std::this_thread::sleep_for( std::chrono::microseconds( static_cast<long long>( std::min( desiredIdleUs, 200000.0 ) ) ) );
                        double actualIdleUs = std::chrono::duration<double, std::micro>( std::chrono::steady_clock::now() - sleepStart ).count();
                        idleDebtUs = std::clamp( actualIdleUs - desiredIdleUs, -50000.0, 50000.0 );
                    } else {
                        idleDebtUs = std::clamp( -desiredIdleUs, -50000.0, 50000.0 );
                    };
                } else {
                    idleDebtUs = 0.0;
                };
            } else {
                idleDebtUs = 0.0;
                std::this_thread::sleep_for( std::chrono::milliseconds( 50 ) );
            };
        };

        cleanupGpu( ctx );
    };
    
    double getGpuLoad() {
        return queryGpuLoad();
    };
#endif

#ifdef ENABLE_VULKAN
    void amdGpuWorker( AmdGpuWorker* worker ) {
        AmdVulkanContext* context = initAmdVulkan( worker->device.physicalDeviceIndex );
        if ( !context ) {
            std::cerr << "Failed to initialize " << worker->device.vendorName << " Vulkan GPU: " << worker->device.name << std::endl;
            return;
        };

        const int blockSize = 256;
        const bool isIntel = ( worker->device.vendor == VulkanGpuVendor::Intel );
        const int gridSize = isIntel ? 64 : 32;
        const int iterations = isIntel ? 13500 : 4500;
        double idleDebtUs = 0.0;
        worker->active = true;

        while ( running ) {
            double duty = worker->dutyCycle.load();

            if ( duty > 0.01 ) {
                auto t0 = std::chrono::steady_clock::now();
                if ( !launchAmdVulkanKernel( context, gridSize, blockSize, iterations ) ) {
                    std::cerr << worker->device.vendorName << " Vulkan GPU worker stopped after a failed dispatch: " << worker->device.name << std::endl;
                    break;
                };
                double workUs = std::chrono::duration<double, std::micro>( std::chrono::steady_clock::now() - t0 ).count();

                if ( duty < 1.0 ) {
                    double desiredIdleUs = ( workUs * ( 1.0 - duty ) / duty ) - idleDebtUs;
                    if ( desiredIdleUs >= 250.0 ) {
                        auto sleepStart = std::chrono::steady_clock::now();
                        std::this_thread::sleep_for( std::chrono::microseconds( static_cast<long long>( std::min( desiredIdleUs, 200000.0 ) ) ) );
                        double actualIdleUs = std::chrono::duration<double, std::micro>( std::chrono::steady_clock::now() - sleepStart ).count();
                        idleDebtUs = std::clamp( actualIdleUs - desiredIdleUs, -50000.0, 50000.0 );
                    } else {
                        idleDebtUs = std::clamp( -desiredIdleUs, -50000.0, 50000.0 );
                    };
                } else {
                    idleDebtUs = 0.0;
                };
            } else {
                idleDebtUs = 0.0;
                std::this_thread::sleep_for( std::chrono::milliseconds( 50 ) );
            };
        };

        worker->active = false;
        cleanupAmdVulkan( context );
    };
#endif

    static double resolvePercentGoalInput( const GoalInput& input ) {
        if ( input.value < 0.0 ) return -1.0;
        if ( input.isPercent ) return input.value;
        if ( input.value > 0.0 && input.value <= 1.0 ) return input.value * 100.0;
        return std::clamp( input.value, 0.0, 100.0 );
    }

public:
    BusyWork( GoalInput cpuGoalInput,
              GoalInput gpuGoalInput,
              int gpuThreads = 1,
              bool enableAmdGpu = true,
              double maxTemp = 90.0,
              double costKwh = 0.0,
              bool forceScroll = false,
              GoalInput amdGoalInput = {},
              bool enableIntelGpu = true,
              GoalInput intelGoalInput = {},
              GoalInput vkGoalInput = {} )
        : cpuMonitor( std::thread::hardware_concurrency() ),
          maxTempCap( maxTemp > 0.0 ? maxTemp : 90.0 ),
          costPerKwh( costKwh ),
          inPlaceRedraw( !forceScroll && supportsAnsiRedraw() ) {
        energyMonitor.setCostPerKwh( costPerKwh );
        cpuCount = std::thread::hardware_concurrency();
        gpuThreadCount = gpuThreads;
        
        // CPU goal is either threads worth of load or a percentage of CPU threads.
        if ( cpuGoalInput.value >= 0.0 ) {
            cpuGoal = cpuGoalInput.isPercent ? static_cast<double>( cpuCount ) * cpuGoalInput.value / 100.0 : cpuGoalInput.value;
        } else {
            // Default: 95% of CPU threads
            cpuGoal = static_cast<double>( cpuCount ) * 0.95;
        };
        
        // Query GPU capabilities
        gpuAvailable = false;
        gpuCoreCount = 0;
        
#ifdef ENABLE_CUDA
        GpuContext* testCtx = initGpu();
        if ( testCtx ) {
            gpuAvailable = true;
            gpuCoreCount = queryGpuCoreCount();
            cleanupGpu( testCtx );
        };
#endif

#ifdef ENABLE_VULKAN
        amdGpuEnabled = enableAmdGpu;
        intelGpuEnabled = enableIntelGpu;
        if ( amdGpuEnabled || intelGpuEnabled ) {
            // Enumerate AMD and Intel Vulkan compute GPUs (plus NVIDIA fallback only if CUDA is unavailable)
            const bool includeNvidiaFallback = !gpuAvailable && ( amdGpuEnabled && intelGpuEnabled );
            amdGpuDevices = enumerateVulkanComputeDevices( amdGpuEnabled, intelGpuEnabled, includeNvidiaFallback );

            std::vector<EnergyMonitor::VulkanDeviceSpec> sensorSpecs;
            sensorSpecs.reserve( amdGpuDevices.size() );
            for ( const auto& dev : amdGpuDevices ) {
                sensorSpecs.push_back( {
                    dev.vendorName,
                    dev.pciBdf,
                    dev.isIntegrated,
                    dev.vendor == VulkanGpuVendor::Intel,
                    dev.vendor == VulkanGpuVendor::AMD
                } );
            }
            energyMonitor.registerVulkanDevices( sensorSpecs );
        };
#else
        ( void )enableAmdGpu;
        ( void )enableIntelGpu;
#endif
        
        // GPU goal is either SMs worth of load or a percentage of detected SM capacity.
        if ( gpuGoalInput.value >= 0.0 ) {
            const double resolvedGpuGoal = ( gpuGoalInput.isPercent && gpuAvailable && gpuCoreCount > 0 )
                ? static_cast<double>( gpuCoreCount ) * gpuGoalInput.value / 100.0
                : gpuGoalInput.value;
            gpuGoal = resolvedGpuGoal;
            if ( gpuAvailable && gpuCoreCount > 0 ) {
                double ratio = std::clamp( resolvedGpuGoal / static_cast<double>( gpuCoreCount ), 0.0, 1.0 );
                gpuDutyCycle = ratio;
#ifdef ENABLE_VULKAN
                vulkanGoalOverridePercent = ratio * 100.0;
#endif
            } else {
#ifdef ENABLE_VULKAN
                vulkanGoalOverridePercent = resolvePercentGoalInput( gpuGoalInput );
#endif
            };
        } else if ( gpuAvailable && gpuCoreCount > 0 ) {
            gpuGoal = static_cast<double>( gpuCoreCount ) * 0.90;
            gpuDutyCycle = 0.90;
        } else {
            gpuGoal = 0.90;
            gpuDutyCycle = 0.90;
        };
#ifdef ENABLE_VULKAN
        if ( vkGoalInput.value >= 0.0 ) {
            vulkanGoalOverridePercent = resolvePercentGoalInput( vkGoalInput );
        };
        if ( amdGoalInput.value >= 0.0 ) {
            amdGoalOverridePercent = resolvePercentGoalInput( amdGoalInput );
        };
        if ( intelGoalInput.value >= 0.0 ) {
            intelGoalOverridePercent = resolvePercentGoalInput( intelGoalInput );
        };
#else
        ( void )amdGoalInput;
        ( void )intelGoalInput;
        ( void )vkGoalInput;
#endif
    };
    
    void printCapabilities() {
        std::cout << "=== System Capabilities ===" << std::endl;
        std::cout << "CPU Threads: " << cpuCount << std::endl;
        
        if ( gpuAvailable ) {
            std::cout << "GPU Available: Yes" << std::endl;
            std::cout << "GPU Multiprocessors (SMs): " << gpuCoreCount << std::endl;
        } else {
            std::cout << "GPU Available: No" << std::endl;
        };

#ifdef ENABLE_VULKAN
        if ( amdGpuEnabled || intelGpuEnabled ) {
            std::cout << "Vulkan Compute GPUs: " << amdGpuDevices.size() << std::endl;
            for ( size_t i = 0; i < amdGpuDevices.size(); ++i ) {
                const auto& device = amdGpuDevices[i];
                const std::string cardName = energyMonitor.getVulkanDrmCardName( i );
                std::cout << "  - [" << device.vendorName << "] " << device.name
                          << " (physical device " << device.physicalDeviceIndex;
                if ( !cardName.empty() ) {
                    std::cout << ", DRM " << cardName;
                } else if ( !device.pciBdf.empty() ) {
                    std::cout << ", PCI " << device.pciBdf;
                }
                std::cout << ", " << ( device.dedicatedComputeQueue ? "async compute queue" : "shared compute queue" ) << ")" << std::endl;
            };
        } else {
            std::cout << "Vulkan Compute GPUs: Disabled" << std::endl;
        };
#endif
        std::cout << "Energy & Thermal Monitoring: Active (real-time power, temperature, and heat-per-watt efficiency tracking)" << std::endl;
        std::cout << "Max Temperature Cap: " << formatTemp( maxTempCap ) << " (warning threshold)" << std::endl;
        
        std::cout << "\n=== Current Configuration ===" << std::endl;
        const double cpuGoalPercent = cpuCount > 0 ? ( cpuGoal.load() / cpuCount ) * 100.0 : 0.0;
        std::cout << "CPU Goal: " << cpuGoal.load() << " threads (" << std::fixed << std::setprecision(1) << cpuGoalPercent << "%)" << std::endl;
        if ( cpuGoal.load() > cpuCount ) {
            const int requestedWorkers = static_cast<int>( std::ceil( cpuGoal.load() ) );
            std::cout << "CPU Overcommit: " << requestedWorkers << " runnable workers; measured CPU load remains capped at " << cpuCount << " threads" << std::endl;
        };
        if ( gpuAvailable && gpuCoreCount > 0 ) {
            std::cout << "GPU Goal: " << gpuGoal.load() << " SMs (" << std::fixed << std::setprecision(1) << ( gpuGoal.load() / gpuCoreCount ) * 100.0 << "%)" << std::endl;
        };
#ifdef ENABLE_VULKAN
        bool shownAmdGoal = false;
        bool shownIntelGoal = false;
        bool shownOtherGoal = false;
        for ( const auto& device : amdGpuDevices ) {
            double displayGoal = targetPercentForDevice( device );
            if ( device.vendor == VulkanGpuVendor::AMD && !shownAmdGoal ) {
                std::cout << "AMD GPU Goal: " << std::fixed << std::setprecision(1) << displayGoal << "%" << std::endl;
                shownAmdGoal = true;
            } else if ( device.vendor == VulkanGpuVendor::Intel && !shownIntelGoal ) {
                std::cout << "Intel GPU Goal: " << std::fixed << std::setprecision(1) << displayGoal << "%" << std::endl;
                shownIntelGoal = true;
            } else if ( device.vendor != VulkanGpuVendor::AMD && device.vendor != VulkanGpuVendor::Intel && !shownOtherGoal ) {
                std::cout << device.vendorName << " Vulkan GPU Goal: " << std::fixed << std::setprecision(1) << displayGoal << "%" << std::endl;
                shownOtherGoal = true;
            }
        }
#endif
        std::cout << "GPU Worker Threads: " << gpuThreadCount << std::endl;
        std::cout << "Electricity Cost: $" << std::fixed << std::setprecision(5) << costPerKwh << " / kWh" << std::endl;
        std::cout << "Display Mode: " << ( inPlaceRedraw ? "In-place terminal redraw (--scroll for scrolling output)" : "Scrolling output" ) << std::endl;
        std::cout << "=========================" << std::endl;
    };
    
    ~BusyWork() {
        stop();
    };
    
    void start() {
        printCapabilities();
        std::cout << "\nStarting workload..." << std::endl;
        
        // Start CPU threads - create worker pool, initially activate ~target count
        const int requestedWorkers = std::max( 1, static_cast<int>( std::ceil( cpuGoal.load() ) ) );
        const int minimumWorkers = ( cpuCount > 1 ) ? cpuCount - 1 : 1;
        int threadsToStart = std::max( minimumWorkers, requestedWorkers );
        const int requestedActiveWorkers = cpuGoal.load() > cpuCount ? requestedWorkers : static_cast<int>( std::round( cpuGoal.load() ) );
        int initialActive = std::clamp( requestedActiveWorkers, 0, threadsToStart );
        for ( int i = 0; i < threadsToStart; ++i ) {
            cpuThreadStates.push_back( std::make_unique<std::atomic<bool>>( i < initialActive ) );
            cpuThreads.emplace_back( &BusyWork::cpuWork, this, i, cpuThreadStates.back().get() );
        };
        
        std::cout << "Started " << threadsToStart << " CPU worker threads (" << initialActive << " active)" << std::endl;
        
        // Start GPU threads if available
        if ( gpuAvailable && gpuThreadCount > 0 ) {
#ifdef ENABLE_CUDA
            for ( int i = 0; i < gpuThreadCount; ++i ) {
                gpuThreads.emplace_back( &BusyWork::gpuWorker, this, i );
            };
            std::cout << "Started " << gpuThreadCount << " GPU worker threads" << std::endl;
#endif
        } else {
            std::cout << "GPU workers: Disabled (no GPU available)" << std::endl;
        };

#ifdef ENABLE_VULKAN
        if ( amdGpuEnabled || intelGpuEnabled ) {
            for ( const auto& device : amdGpuDevices ) {
                double targetPct = targetPercentForDevice( device );
                double initialDuty = std::clamp( targetPct / 100.0, 0.02, 1.0 );
                amdGpuWorkers.push_back( std::make_unique<AmdGpuWorker>( device, targetPct, initialDuty ) );
                amdGpuThreads.emplace_back( &BusyWork::amdGpuWorker, this, amdGpuWorkers.back().get() );
            };
            if ( !amdGpuThreads.empty() ) {
                std::cout << "Started " << amdGpuThreads.size() << " " << vulkanMetricPrefix() << " Vulkan worker thread"
                          << ( amdGpuThreads.size() == 1 ? "" : "s" ) << std::endl;
            };
        };
#endif
        
        // Start monitor thread
        monitorThread = std::thread( &BusyWork::monitor, this );
    };
    
    void stop() {
        running = false;
        
        for ( auto& thread : cpuThreads ) {
            if ( thread.joinable() ) {
                thread.join();
            };
        };
        
        for ( auto& thread : gpuThreads ) {
            if ( thread.joinable() ) {
                thread.join();
            };
        };

#ifdef ENABLE_VULKAN
        for ( auto& thread : amdGpuThreads ) {
            if ( thread.joinable() ) {
                thread.join();
            };
        };
#endif
        
        if ( monitorThread.joinable() ) {
            monitorThread.join();
        };
    };
    
    void waitForSignal() {
        {
            std::lock_guard<std::mutex> lock( outputMutex );
            if ( inPlaceRedraw ) {
                std::cout << "Press Enter to stop...\033[K" << std::flush;
                prevCursorUp = 0;
            } else {
                std::cout << "Press Enter to stop..." << std::endl;
            };
        }
        int ch = std::cin.get();
        {
            std::lock_guard<std::mutex> lock( outputMutex );
            running = false;
            if ( inPlaceRedraw && ch == EOF ) {
                std::cout << "\n" << std::flush;
            };
        }
        stop();
    };
};

void printUsage( const char* programName ) {
    std::cout << "Usage: " << programName << " [OPTIONS]" << std::endl;
    std::cout << "\nGenerate CPU and GPU heat through controlled computational workload." << std::endl;
    std::cout << "\nOptions:" << std::endl;
    std::cout << "  --cpugoal N|N%       CPU goal as threads or % of CPU threads; values >100% overcommit workers (default: 95%)" << std::endl;
    std::cout << "  --gpugoal N|N%       NVIDIA goal as SMs or % of SM capacity (default: 90%)" << std::endl;
    std::cout << "  --intelgoal N|N%     Intel Vulkan goal as %, fraction (0-1), or N% (default: 90%)" << std::endl;
    std::cout << "  --amdgoal N|N%       AMD Vulkan goal as %, fraction (0-1), or N% (default: 90%)" << std::endl;
    std::cout << "  --vkgoal N|N%        Goal for all Vulkan compute GPUs (Intel & AMD) (default: 90%)" << std::endl;
    std::cout << "  --gputhreads N       Number of GPU worker threads (default: 1)" << std::endl;
    std::cout << "  --no-intel-gpu       Disable automatic Intel Vulkan compute workers" << std::endl;
    std::cout << "  --no-amd-gpu         Disable automatic AMD Vulkan compute workers" << std::endl;
    std::cout << "  --no-vulkan-gpu      Disable all automatic Vulkan compute workers" << std::endl;
    std::cout << "  -m, --max-temp N     Max temperature cap in °C before warnings (default: 90.0)" << std::endl;
    std::cout << "  -k, --kwh N          Cost of electricity per kWh in dollars (default: 0.11977; saved to ~/.config/busywork.json)" << std::endl;
    std::cout << "  -s, --scroll         Scroll status updates instead of redrawing in place" << std::endl;
    std::cout << "  -h, --help           Show this help message" << std::endl;
    std::cout << "\nRun without arguments to see system capabilities." << std::endl;
    std::cout << "Settings: ~/.config/busywork.json (\"cost_per_kwh\"); cwd busywork.json is also read if present." << std::endl;
};

int main( int argc, char* argv[] ) {
    GoalInput cpuGoal;    // -1 means use default
    GoalInput gpuGoal;    // -1 means use default
    GoalInput amdGoal;    // -1 means use default
    GoalInput intelGoal;  // -1 means use default
    GoalInput vkGoal;     // -1 means use default
    int gpuThreads = 1;
    bool enableAmdGpu = true;
    bool enableIntelGpu = true;
    double maxTemp = 90.0;
    double costPerKwh = DEFAULT_COST_PER_KWH;
    bool costFromCli = false;
    bool forceScroll = false;
    ( void )loadCostPerKwhFromSettings( costPerKwh );
    
    static struct option longOptions[] = {
        { "cpugoal", required_argument, 0, 'c' },
        { "gpugoal", required_argument, 0, 'g' },
        { "amdgoal", required_argument, 0, 'A' },
        { "intelgoal", required_argument, 0, 'I' },
        { "vkgoal", required_argument, 0, 'V' },
        { "gputhreads", required_argument, 0, 't' },
        { "no-amd-gpu", no_argument, 0, 'a' },
        { "no-intel-gpu", no_argument, 0, 'i' },
        { "no-vulkan-gpu", no_argument, 0, 'X' },
        { "max-temp", required_argument, 0, 'm' },
        { "tempcap", required_argument, 0, 'm' },
        { "kwh", required_argument, 0, 'k' },
        { "cost-per-kwh", required_argument, 0, 'k' },
        { "scroll", no_argument, 0, 's' },
        { "help", no_argument, 0, 'h' },
        { 0, 0, 0, 0 }
    };
    
    int opt;
    int optionIndex = 0;
    
    while ( ( opt = getopt_long( argc, argv, "hc:g:A:I:V:t:m:aiXk:s", longOptions, &optionIndex ) ) != -1 ) {
        try {
            switch ( opt ) {
                case 'c':
                    cpuGoal = parseGoalInput( "--cpugoal", optarg, true );
                    break;
                case 'g':
                    gpuGoal = parseGoalInput( "--gpugoal", optarg );
                    break;
                case 'A':
                    amdGoal = parseGoalInput( "--amdgoal", optarg );
                    break;
                case 'I':
                    intelGoal = parseGoalInput( "--intelgoal", optarg );
                    break;
                case 'V':
                    vkGoal = parseGoalInput( "--vkgoal", optarg );
                    break;
                case 't':
                    gpuThreads = std::stoi( optarg );
                    break;
                case 'a':
                    enableAmdGpu = false;
                    break;
                case 'i':
                    enableIntelGpu = false;
                    break;
                case 'X':
                    enableAmdGpu = false;
                    enableIntelGpu = false;
                    break;
                case 'm':
                    maxTemp = std::stod( optarg );
                    break;
                case 'k':
                    costPerKwh = std::stod( optarg );
                    if ( costPerKwh < 0.0 ) {
                        std::cerr << "Error: Electricity cost per kWh cannot be negative." << std::endl;
                        return 1;
                    };
                    costFromCli = true;
                    break;
                case 's':
                    forceScroll = true;
                    break;
                case 'h':
                    printUsage( argv[0] );
                    return 0;
                default:
                    printUsage( argv[0] );
                    return 1;
            };
        } catch ( const std::exception& e ) {
            std::cerr << "Error: " << e.what() << std::endl;
            return 1;
        };
    };
    
    if ( costFromCli ) {
        if ( !saveCostPerKwhToSettings( costPerKwh ) ) {
            std::cerr << "Warning: could not save cost_per_kwh to " << busyworkSettingsPath() << std::endl;
        };
    };

    BusyWork busy( cpuGoal, gpuGoal, gpuThreads, enableAmdGpu, maxTemp, costPerKwh, forceScroll, amdGoal, enableIntelGpu, intelGoal, vkGoal );
    busy.start();
    busy.waitForSignal();
    
    return 0;
};
