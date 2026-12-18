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
#include <cstdlib>
#include <cstring>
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
private:
    std::string cpuTempHwmonPath;
    std::string cpuRaplPath;
    std::vector<std::string> amdHwmonPaths;
    
    long long prevRaplEnergyUj = -1;
    std::chrono::steady_clock::time_point prevRaplTime;
    
    double accumulatedJoules = 0.0;
    std::chrono::steady_clock::time_point prevSampleTime;
    bool hasPrevSampleTime = false;
    double costPerKwh = 0.0;
    
    std::string readFileFirstLine( const std::string& path ) {
        std::ifstream file( path );
        if ( !file.is_open() ) return "";
        std::string line;
        std::getline( file, line );
        return line;
    }

    void discoverHwmonSensors() {
        for ( int i = 0; i < 32; ++i ) {
            std::string basePath = "/sys/class/hwmon/hwmon" + std::to_string( i );
            std::string name = readFileFirstLine( basePath + "/name" );
            if ( name.empty() ) continue;
            
            if ( cpuTempHwmonPath.empty() && 
                 ( name == "k10temp" || name == "coretemp" || name == "zenpower" || name == "cpu_thermal" ) ) {
                if ( !readFileFirstLine( basePath + "/temp1_input" ).empty() ) {
                    cpuTempHwmonPath = basePath + "/temp1_input";
                }
            }
            
            if ( name == "amdgpu" ) {
                amdHwmonPaths.push_back( basePath );
            }
        }
        
        std::string raplPath = "/sys/class/powercap/intel-rapl:0/energy_uj";
        std::ifstream testRapl( raplPath );
        if ( testRapl.is_open() ) {
            cpuRaplPath = raplPath;
        }
    }

public:
    EnergyMonitor() {
        discoverHwmonSensors();
    }
    
    void setCostPerKwh( double cost ) {
        costPerKwh = cost;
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
    
    void sampleAmdGpu( size_t index, double& powerWatts, double& tempC ) {
        powerWatts = 0.0;
        tempC = 0.0;
        if ( index >= amdHwmonPaths.size() ) return;
        const std::string& basePath = amdHwmonPaths[index];
        
        std::string pStr = readFileFirstLine( basePath + "/power1_input" );
        if ( pStr.empty() ) {
            pStr = readFileFirstLine( basePath + "/power1_average" );
        }
        if ( !pStr.empty() ) {
            try {
                powerWatts = std::stod( pStr ) / 1000000.0;
            } catch ( ... ) {}
        }
        
        std::string tStr = readFileFirstLine( basePath + "/temp1_input" );
        if ( !tStr.empty() ) {
            try {
                tempC = std::stod( tStr ) / 1000.0;
            } catch ( ... ) {}
        }
    }

    double sampleAmdGpuUtilizationPercent( size_t index ) {
        if ( index >= amdHwmonPaths.size() ) return -1.0;
        std::string bStr = readFileFirstLine( amdHwmonPaths[index] + "/device/gpu_busy_percent" );
        if ( bStr.empty() ) return -1.0;
        try {
            return std::clamp( std::stod( bStr ), 0.0, 100.0 );
        } catch ( ... ) {
            return -1.0;
        }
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
#endif
        }
        
        // AMD Vulkan GPUs
        double totalAmdDuty = 0.0;
        double totalAmdPower = 0.0;
        for ( size_t i = 0; i < amdWorkersInfo.size(); ++i ) {
            double pWatts = 0.0;
            double tDeg = 0.0;
            sampleAmdGpu( i, pWatts, tDeg );
            
            if ( pWatts <= 0.001 ) {
                double duty = amdWorkersInfo[i].second;
                pWatts = 10.0 + duty * 25.0;
            }
            
            m.amdGpuPowers.push_back( pWatts );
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
    double amdGoalOverridePercent = -1.0;
    bool amdGpuEnabled = false;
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
        
        while ( running ) {
#ifdef ENABLE_VULKAN
            std::vector<double> amdBusySums( amdGpuWorkers.size(), 0.0 );
            std::vector<int> amdBusyCounts( amdGpuWorkers.size(), 0 );
#endif
            for ( int step = 0; step < 50 && running; ++step ) {
                std::this_thread::sleep_for( std::chrono::milliseconds( 100 ) );
#ifdef ENABLE_VULKAN
                for ( size_t i = 0; i < amdGpuWorkers.size(); ++i ) {
                    if ( !amdGpuWorkers[i]->active.load() ) continue;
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
            oss << "  AMD Vulkan GPU: " << worker->device.name;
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
                thermalWarnings.push_back( "AMD GPU (" + amdGpuWorkers[i]->device.name + ") temperature " + formatTemp( metrics.amdGpuTemps[i] ) + " exceeded cap (" + formatTemp( maxTempCap ) + ")" );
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
            oss << "    AMD GPU Heat/Watt: " << std::setprecision(3) << metrics.amdHeatPerWatt << " duty/W"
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
            std::cerr << "Failed to initialize AMD Vulkan GPU: " << worker->device.name << std::endl;
            return;
        };

        const int blockSize = 256;
        const int gridSize = 32;
        const int iterations = 4500;
        double idleDebtUs = 0.0;
        worker->active = true;

        while ( running ) {
            double duty = worker->dutyCycle.load();

            if ( duty > 0.01 ) {
                auto t0 = std::chrono::steady_clock::now();
                if ( !launchAmdVulkanKernel( context, gridSize, blockSize, iterations ) ) {
                    std::cerr << "AMD Vulkan GPU worker stopped after a failed dispatch: " << worker->device.name << std::endl;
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

public:
    BusyWork( GoalInput cpuGoalInput, GoalInput gpuGoalInput, int gpuThreads = 1, bool enableAmdGpu = true, double maxTemp = 90.0, double costKwh = 0.0, bool forceScroll = false, GoalInput amdGoalInput = {} )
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
        if ( amdGpuEnabled ) {
            amdGpuDevices = enumerateAmdVulkanDevices();
        };
#else
        ( void )enableAmdGpu;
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
                if ( amdGoalInput.value < 0.0 ) {
                    amdGoalOverridePercent = ratio * 100.0;
                };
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
        if ( amdGoalInput.value >= 0.0 ) {
            amdGoalOverridePercent = amdGoalInput.isPercent
                ? amdGoalInput.value
                : ( amdGoalInput.value <= 1.0 && amdGoalInput.value > 0.0 ) ? ( amdGoalInput.value * 100.0 ) : std::clamp( amdGoalInput.value, 0.0, 100.0 );
        };
#else
        ( void )amdGoalInput;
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
        if ( amdGpuEnabled ) {
            std::cout << "AMD Vulkan GPUs: " << amdGpuDevices.size() << std::endl;
            for ( const auto& device : amdGpuDevices ) {
                std::cout << "  - " << device.name << " (physical device " << device.physicalDeviceIndex
                          << ", " << ( device.dedicatedComputeQueue ? "async compute queue" : "shared compute queue" ) << ")" << std::endl;
            };
        } else {
            std::cout << "AMD Vulkan GPUs: Disabled" << std::endl;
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
        if ( amdGpuEnabled && !amdGpuDevices.empty() ) {
            double displayGoal = ( amdGoalOverridePercent >= 0.0 ) ? amdGoalOverridePercent : 90.0;
            std::cout << "AMD GPU Goal: " << std::fixed << std::setprecision(1) << displayGoal << "%" << std::endl;
        };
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
        if ( amdGpuEnabled ) {
            for ( const auto& device : amdGpuDevices ) {
                double targetPct = ( amdGoalOverridePercent >= 0.0 ) ? amdGoalOverridePercent : 90.0;
                double initialAmdDuty = std::clamp( targetPct / 100.0, 0.02, 1.0 );
                amdGpuWorkers.push_back( std::make_unique<AmdGpuWorker>( device, targetPct, initialAmdDuty ) );
                amdGpuThreads.emplace_back( &BusyWork::amdGpuWorker, this, amdGpuWorkers.back().get() );
            };
            if ( !amdGpuThreads.empty() ) {
                std::cout << "Started " << amdGpuThreads.size() << " AMD Vulkan GPU worker threads" << std::endl;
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
    std::cout << "  --amdgoal N|N%       AMD Vulkan goal as %, fraction (0-1), or N% (default: 90%)" << std::endl;
    std::cout << "  --gputhreads N       Number of GPU worker threads (default: 1)" << std::endl;
    std::cout << "  --no-amd-gpu         Disable automatic AMD Vulkan compute workers" << std::endl;
    std::cout << "  -m, --max-temp N     Max temperature cap in °C before warnings (default: 90.0)" << std::endl;
    std::cout << "  -k, --kwh N          Cost of electricity per kWh in dollars (default: 0.11977; saved to ~/.config/busywork.json)" << std::endl;
    std::cout << "  -s, --scroll         Scroll status updates instead of redrawing in place" << std::endl;
    std::cout << "  -h, --help           Show this help message" << std::endl;
    std::cout << "\nRun without arguments to see system capabilities." << std::endl;
    std::cout << "Settings: ~/.config/busywork.json (\"cost_per_kwh\"); cwd busywork.json is also read if present." << std::endl;
};

int main( int argc, char* argv[] ) {
    GoalInput cpuGoal;  // -1 means use default
    GoalInput gpuGoal;  // -1 means use default
    GoalInput amdGoal;  // -1 means use default
    int gpuThreads = 1;
    bool enableAmdGpu = true;
    double maxTemp = 90.0;
    double costPerKwh = DEFAULT_COST_PER_KWH;
    bool costFromCli = false;
    bool forceScroll = false;
    ( void )loadCostPerKwhFromSettings( costPerKwh );
    
    static struct option longOptions[] = {
        { "cpugoal", required_argument, 0, 'c' },
        { "gpugoal", required_argument, 0, 'g' },
        { "amdgoal", required_argument, 0, 'A' },
        { "gputhreads", required_argument, 0, 't' },
        { "no-amd-gpu", no_argument, 0, 'a' },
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
    
    while ( ( opt = getopt_long( argc, argv, "hc:g:A:t:m:ak:s", longOptions, &optionIndex ) ) != -1 ) {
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
                case 't':
                    gpuThreads = std::stoi( optarg );
                    break;
                case 'a':
                    enableAmdGpu = false;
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

    BusyWork busy( cpuGoal, gpuGoal, gpuThreads, enableAmdGpu, maxTemp, costPerKwh, forceScroll, amdGoal );
    busy.start();
    busy.waitForSignal();
    
    return 0;
};
