#include "EnergyBalanceModel.h"

#define DOCTEST_CONFIG_IMPLEMENT
#include <doctest.h>
#include "doctest_utils.h"
#ifdef HELIOS_CUDA_AVAILABLE
#ifdef _WIN32
#include <io.h>
#define HELIOS_TEST_DUP _dup
#define HELIOS_TEST_DUP2 _dup2
#define HELIOS_TEST_CLOSE _close
#else
#include <unistd.h>
#define HELIOS_TEST_DUP dup
#define HELIOS_TEST_DUP2 dup2
#define HELIOS_TEST_CLOSE close
#endif
#endif

using namespace helios;

float err_tol = 1e-3;

DOCTEST_TEST_CASE("EnergyBalanceModel Equilibrium Test") {
    Context context_test;
    std::vector<uint> UUIDs;
    UUIDs.push_back(context_test.addPatch(make_vec3(1, 2, 3), make_vec2(3, 2)));
    UUIDs.push_back(context_test.addTriangle(make_vec3(4, 5, 6), make_vec3(5, 5, 6), make_vec3(5, 6, 6)));

    float Tref = 350;
    context_test.setPrimitiveData(UUIDs, "radiation_flux_LW", float(2.f * 5.67e-8 * pow(Tref, 4)));
    context_test.setPrimitiveData(UUIDs, "air_temperature", Tref);

    EnergyBalanceModel energymodeltest(&context_test);
    energymodeltest.disableMessages();
    energymodeltest.addRadiationBand("LW");
    DOCTEST_CHECK_NOTHROW(energymodeltest.run());

    for (int p = 0; p < UUIDs.size(); p++) {
        float T;
        DOCTEST_CHECK_NOTHROW(context_test.getPrimitiveData(UUIDs.at(p), "temperature", T));
        DOCTEST_CHECK(T == doctest::Approx(Tref).epsilon(err_tol));
    }
}

DOCTEST_TEST_CASE("EnergyBalanceModel Energy Budget Closure") {
    Context context_2;
    std::vector<uint> UUIDs_2;
    UUIDs_2.push_back(context_2.addPatch(make_vec3(1, 2, 3), make_vec2(3, 2)));
    UUIDs_2.push_back(context_2.addTriangle(make_vec3(4, 5, 6), make_vec3(5, 5, 6), make_vec3(5, 6, 6)));

    float T = 300;
    context_2.setPrimitiveData(UUIDs_2, "radiation_flux_LW", float(2.f * 5.67e-8 * pow(T, 4)));
    context_2.setPrimitiveData(UUIDs_2, "radiation_flux_SW", float(300.f));
    context_2.setPrimitiveData(UUIDs_2, "air_temperature", T);

    EnergyBalanceModel energymodel_2(&context_2);
    energymodel_2.disableMessages();
    energymodel_2.addRadiationBand("LW");
    energymodel_2.addRadiationBand("SW");
    DOCTEST_CHECK_NOTHROW(energymodel_2.run());

    for (int p = 0; p < UUIDs_2.size(); p++) {
        float sensible_flux, latent_flux, R, temperature;
        float Rin = 0;

        DOCTEST_CHECK_NOTHROW(context_2.getPrimitiveData(UUIDs_2.at(p), "sensible_flux", sensible_flux));
        DOCTEST_CHECK_NOTHROW(context_2.getPrimitiveData(UUIDs_2.at(p), "latent_flux", latent_flux));
        DOCTEST_CHECK_NOTHROW(context_2.getPrimitiveData(UUIDs_2.at(p), "radiation_flux_LW", R));
        Rin += R;
        DOCTEST_CHECK_NOTHROW(context_2.getPrimitiveData(UUIDs_2.at(p), "radiation_flux_SW", R));
        Rin += R;
        DOCTEST_CHECK_NOTHROW(context_2.getPrimitiveData(UUIDs_2.at(p), "temperature", temperature));

        float Rout = 2.f * 5.67e-8 * pow(temperature, 4);
        float resid = Rin - Rout - sensible_flux - latent_flux;
        DOCTEST_CHECK(resid == doctest::Approx(0.0f).epsilon(err_tol));
    }
}

DOCTEST_TEST_CASE("EnergyBalanceModel Temperature Solution Check 1") {
    Context context_3;
    uint UUID_3 = context_3.addPatch(make_vec3(1, 2, 3), make_vec2(3, 2));

    float T = 312.f;
    context_3.setPrimitiveData(UUID_3, "radiation_flux_LW", float(5.67e-8 * pow(T, 4)));
    context_3.setPrimitiveData(UUID_3, "radiation_flux_SW", float(350.f));
    context_3.setPrimitiveData(UUID_3, "wind_speed", float(1.244f));
    context_3.setPrimitiveData(UUID_3, "moisture_conductance", float(0.05f));
    context_3.setPrimitiveData(UUID_3, "air_humidity", float(0.4f));
    context_3.setPrimitiveData(UUID_3, "air_pressure", float(956789));
    context_3.setPrimitiveData(UUID_3, "other_surface_flux", float(150.f));
    context_3.setPrimitiveData(UUID_3, "air_temperature", T);
    context_3.setPrimitiveData(UUID_3, "twosided_flag", uint(0));

    EnergyBalanceModel energymodel_3(&context_3);
    energymodel_3.disableMessages();
    energymodel_3.addRadiationBand("LW");
    energymodel_3.addRadiationBand("SW");
    DOCTEST_CHECK_NOTHROW(energymodel_3.run());

    float sensible_flux, latent_flux, temperature;
    float sensible_flux_exact = 48.7017;
    float latent_flux_exact = 21.6094;
    float temperature_exact = 329.307;

    DOCTEST_CHECK_NOTHROW(context_3.getPrimitiveData(UUID_3, "sensible_flux", sensible_flux));
    DOCTEST_CHECK_NOTHROW(context_3.getPrimitiveData(UUID_3, "latent_flux", latent_flux));
    DOCTEST_CHECK_NOTHROW(context_3.getPrimitiveData(UUID_3, "temperature", temperature));

    DOCTEST_CHECK(sensible_flux == doctest::Approx(sensible_flux_exact).epsilon(err_tol));
    DOCTEST_CHECK(latent_flux == doctest::Approx(latent_flux_exact).epsilon(err_tol));
    DOCTEST_CHECK(temperature == doctest::Approx(temperature_exact).epsilon(err_tol));
}

DOCTEST_TEST_CASE("EnergyBalanceModel rejects a negative or non-finite moisture conductance") {
    // Regression test. A negative "moisture_conductance" (e.g., from a stomatal model evaluated with strongly negative net photosynthesis) was used as given, which
    // reversed the leaf's transpiration: water condensed onto it and it gained latent heat. It is now an error.
    for (float conductance: {-0.05f, std::numeric_limits<float>::quiet_NaN()}) {
        Context context;
        uint UUID = context.addPatch();
        context.setPrimitiveData(UUID, "radiation_flux_LW", float(5.67e-8 * pow(300.f, 4)));
        context.setPrimitiveData(UUID, "radiation_flux_SW", 350.f);
        context.setPrimitiveData(UUID, "air_temperature", 300.f);
        context.setPrimitiveData(UUID, "air_humidity", 0.4f);
        context.setPrimitiveData(UUID, "moisture_conductance", conductance);
        EnergyBalanceModel energymodel(&context);
        energymodel.disableMessages();
        energymodel.addRadiationBand("LW");
        energymodel.addRadiationBand("SW");
        DOCTEST_CHECK_THROWS_WITH_AS(energymodel.run(), doctest::Contains("moisture_conductance"), std::runtime_error);
    }
}

DOCTEST_TEST_CASE("EnergyBalanceModel Temperature Solution Check 2 - Object Length") {
    Context context_3;
    uint UUID_3 = context_3.addPatch(make_vec3(1, 2, 3), make_vec2(3, 2));

    float T = 312.f;
    context_3.setPrimitiveData(UUID_3, "radiation_flux_LW", float(5.67e-8 * pow(T, 4)));
    context_3.setPrimitiveData(UUID_3, "radiation_flux_SW", float(350.f));
    context_3.setPrimitiveData(UUID_3, "wind_speed", float(1.244f));
    context_3.setPrimitiveData(UUID_3, "moisture_conductance", float(0.05f));
    context_3.setPrimitiveData(UUID_3, "air_humidity", float(0.4f));
    context_3.setPrimitiveData(UUID_3, "air_pressure", float(956789));
    context_3.setPrimitiveData(UUID_3, "other_surface_flux", float(150.f));
    context_3.setPrimitiveData(UUID_3, "air_temperature", T);
    context_3.setPrimitiveData(UUID_3, "twosided_flag", uint(0));

    EnergyBalanceModel energymodel_3(&context_3);
    energymodel_3.disableMessages();
    energymodel_3.addRadiationBand("LW");
    energymodel_3.addRadiationBand("SW");

    // Use object length instead of sqrt(area)
    context_3.setPrimitiveData(UUID_3, "object_length", float(0.374f));
    DOCTEST_CHECK_NOTHROW(energymodel_3.run());

    float sensible_flux, latent_flux, temperature;
    float sensible_flux_exact = 89.2024;
    float latent_flux_exact = 20.0723;
    float temperature_exact = 324.386;

    DOCTEST_CHECK_NOTHROW(context_3.getPrimitiveData(UUID_3, "sensible_flux", sensible_flux));
    DOCTEST_CHECK_NOTHROW(context_3.getPrimitiveData(UUID_3, "latent_flux", latent_flux));
    DOCTEST_CHECK_NOTHROW(context_3.getPrimitiveData(UUID_3, "temperature", temperature));

    DOCTEST_CHECK(sensible_flux == doctest::Approx(sensible_flux_exact).epsilon(err_tol));
    DOCTEST_CHECK(latent_flux == doctest::Approx(latent_flux_exact).epsilon(err_tol));
    DOCTEST_CHECK(temperature == doctest::Approx(temperature_exact).epsilon(err_tol));
}

DOCTEST_TEST_CASE("EnergyBalanceModel Temperature Solution Check 3 - Manual Boundary Layer Conductance") {
    Context context_3;
    uint UUID_3 = context_3.addPatch(make_vec3(1, 2, 3), make_vec2(3, 2));

    float T = 312.f;
    context_3.setPrimitiveData(UUID_3, "radiation_flux_LW", float(5.67e-8 * pow(T, 4)));
    context_3.setPrimitiveData(UUID_3, "radiation_flux_SW", float(350.f));
    context_3.setPrimitiveData(UUID_3, "wind_speed", float(1.244f));
    context_3.setPrimitiveData(UUID_3, "moisture_conductance", float(0.05f));
    context_3.setPrimitiveData(UUID_3, "air_humidity", float(0.4f));
    context_3.setPrimitiveData(UUID_3, "air_pressure", float(956789));
    context_3.setPrimitiveData(UUID_3, "other_surface_flux", float(150.f));
    context_3.setPrimitiveData(UUID_3, "air_temperature", T);
    context_3.setPrimitiveData(UUID_3, "twosided_flag", uint(0));

    EnergyBalanceModel energymodel_3(&context_3);
    energymodel_3.disableMessages();
    energymodel_3.addRadiationBand("LW");
    energymodel_3.addRadiationBand("SW");

    // Manually set boundary-layer conductance
    context_3.setPrimitiveData(UUID_3, "boundarylayer_conductance", float(0.134f));
    DOCTEST_CHECK_NOTHROW(energymodel_3.run());

    float sensible_flux, latent_flux, temperature;
    float sensible_flux_exact = 61.5411f;
    float latent_flux_exact = 21.6718f;
    float temperature_exact = 327.701f;

    DOCTEST_CHECK_NOTHROW(context_3.getPrimitiveData(UUID_3, "sensible_flux", sensible_flux));
    DOCTEST_CHECK_NOTHROW(context_3.getPrimitiveData(UUID_3, "latent_flux", latent_flux));
    DOCTEST_CHECK_NOTHROW(context_3.getPrimitiveData(UUID_3, "temperature", temperature));

    DOCTEST_CHECK(sensible_flux == doctest::Approx(sensible_flux_exact).epsilon(err_tol));
    DOCTEST_CHECK(latent_flux == doctest::Approx(latent_flux_exact).epsilon(err_tol));
    DOCTEST_CHECK(temperature == doctest::Approx(temperature_exact).epsilon(err_tol));
}

DOCTEST_TEST_CASE("EnergyBalanceModel Optional Primitive Data Output Check") {
    Context context_4;
    uint UUID_4 = context_4.addPatch(make_vec3(1, 2, 3), make_vec2(3, 2));

    EnergyBalanceModel energymodel_4(&context_4);
    energymodel_4.disableMessages();
    energymodel_4.addRadiationBand("LW");
    DOCTEST_CHECK_NOTHROW(energymodel_4.optionalOutputPrimitiveData("boundarylayer_conductance_out"));
    DOCTEST_CHECK_NOTHROW(energymodel_4.optionalOutputPrimitiveData("vapor_pressure_deficit"));

    context_4.setPrimitiveData(UUID_4, "radiation_flux_LW", 0.f);
    DOCTEST_CHECK_NOTHROW(energymodel_4.run());

    DOCTEST_CHECK(context_4.doesPrimitiveDataExist(UUID_4, "vapor_pressure_deficit"));
    DOCTEST_CHECK(context_4.doesPrimitiveDataExist(UUID_4, "boundarylayer_conductance_out"));
}

DOCTEST_TEST_CASE("EnergyBalanceModel Dynamic Model Check") {
    Context context_5;
    float dt_5 = 1.f, T_5 = 3600, To_5 = 300.f, cp_5 = 2000;
    float Rlow = 50.f, Rhigh = 500.f;

    uint UUID_5 = context_5.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1));
    context_5.setPrimitiveData(UUID_5, "radiation_flux_SW", Rlow);
    context_5.setPrimitiveData(UUID_5, "temperature", To_5);
    context_5.setPrimitiveData(UUID_5, "heat_capacity", cp_5);
    context_5.setPrimitiveData(UUID_5, "twosided_flag", uint(0));
    context_5.setPrimitiveData(UUID_5, "emissivity_SW", 0.f);

    EnergyBalanceModel energybalance_5(&context_5);
    energybalance_5.disableMessages();
    energybalance_5.addRadiationBand("SW");
    DOCTEST_CHECK_NOTHROW(energybalance_5.optionalOutputPrimitiveData("boundarylayer_conductance_out"));

    std::vector<float> temperature_dyn;
    int N = round(T_5 / dt_5);
    for (int t = 0; t < N; t++) {
        if (t > 0.5f * N) {
            context_5.setPrimitiveData(UUID_5, "radiation_flux_SW", Rhigh);
        }
        DOCTEST_CHECK_NOTHROW(energybalance_5.run(dt_5));

        float temp;
        DOCTEST_CHECK_NOTHROW(context_5.getPrimitiveData(UUID_5, "temperature", temp));
        temperature_dyn.push_back(temp);
    }

    float gH_5;
    DOCTEST_CHECK_NOTHROW(context_5.getPrimitiveData(UUID_5, "boundarylayer_conductance_out", gH_5));
    float tau_5 = cp_5 / gH_5 / 29.25f;

    context_5.setPrimitiveData(UUID_5, "radiation_flux_SW", Rlow);
    DOCTEST_CHECK_NOTHROW(energybalance_5.run());
    float Tlow;
    DOCTEST_CHECK_NOTHROW(context_5.getPrimitiveData(UUID_5, "temperature", Tlow));

    context_5.setPrimitiveData(UUID_5, "radiation_flux_SW", Rhigh);
    DOCTEST_CHECK_NOTHROW(energybalance_5.run());
    float Thigh;
    DOCTEST_CHECK_NOTHROW(context_5.getPrimitiveData(UUID_5, "temperature", Thigh));

    float err = 0;
    for (int t = round(0.5f * N); t < N; t++) {
        float time = dt_5 * (t - round(0.5f * N));
        float temperature_ref = Tlow + (Thigh - Tlow) * (1.f - exp(-time / tau_5));
        err += pow(temperature_ref - temperature_dyn.at(t), 2);
    }

    err = sqrt(err / float(N));
    DOCTEST_CHECK(err == doctest::Approx(0.0f).epsilon(0.2f));
}

DOCTEST_TEST_CASE("EnergyBalanceModel Enable/Disable Messages") {
    Context context_enable;
    EnergyBalanceModel testModel(&context_enable);

    DOCTEST_CHECK_NOTHROW(testModel.enableMessages());
    DOCTEST_CHECK_NOTHROW(testModel.disableMessages());
}

DOCTEST_TEST_CASE("EnergyBalanceModel Radiation Band Management") {
    Context context_radiation;
    EnergyBalanceModel testModel(&context_radiation);

    DOCTEST_CHECK_NOTHROW(testModel.addRadiationBand("LW"));
    DOCTEST_CHECK_NOTHROW(testModel.addRadiationBand("LW")); // Should not duplicate
    DOCTEST_CHECK_NOTHROW(testModel.addRadiationBand("SW"));
}

DOCTEST_TEST_CASE("EnergyBalanceModel Optional Output Primitive Data") {
    Context context_output;
    EnergyBalanceModel testModel(&context_output);

    DOCTEST_CHECK_NOTHROW(testModel.optionalOutputPrimitiveData("boundarylayer_conductance_out"));

    bool has_cerr_output;
    {
        capture_cerr cerr_buffer;
        testModel.optionalOutputPrimitiveData("invalid_label"); // Should print warning
        has_cerr_output = cerr_buffer.has_output();
    } // capture destroyed here before assertion
    DOCTEST_CHECK(has_cerr_output);
}

DOCTEST_TEST_CASE("EnergyBalanceModel Print Default Value Report") {
    Context context_print;
    EnergyBalanceModel testModel(&context_print);

    std::stringstream buffer;
    std::streambuf *old = std::cout.rdbuf(buffer.rdbuf()); // Redirect std::cout

    DOCTEST_CHECK_NOTHROW(testModel.printDefaultValueReport());

    std::cout.rdbuf(old); // Restore std::cout

    std::string output = buffer.str();
    std::vector<std::string> required_keywords = {"surface temperature", "air pressure", "air temperature", "air humidity", "boundary-layer conductance", "moisture conductance", "surface humidity", "two-sided flag", "evaporating faces"};

    for (const auto &keyword: required_keywords) {
        DOCTEST_CHECK(output.find(keyword) != std::string::npos);
    }
}

DOCTEST_TEST_CASE("EnergyBalanceModel Print Default Value Report with UUIDs") {
    Context context_print;
    EnergyBalanceModel testModel(&context_print);
    std::vector<uint> testUUIDs;
    testUUIDs.push_back(context_print.addPatch(make_vec3(1, 2, 3), make_vec2(3, 2)));

    std::stringstream buffer;
    std::streambuf *old = std::cout.rdbuf(buffer.rdbuf()); // Redirect std::cout

    DOCTEST_CHECK_NOTHROW(testModel.printDefaultValueReport(testUUIDs));

    std::cout.rdbuf(old); // Restore std::cout

    std::string output = buffer.str();
    std::vector<std::string> required_keywords = {"surface temperature", "air pressure", "air temperature", "air humidity", "boundary-layer conductance", "moisture conductance", "surface humidity", "two-sided flag", "evaporating faces"};

    for (const auto &keyword: required_keywords) {
        DOCTEST_CHECK(output.find(keyword) != std::string::npos);
    }
}

DOCTEST_TEST_CASE("EnergyBalanceModel Additional Dynamic Model Check") {
    Context context_dyn;
    float dt = 1.f, Tfinal = 3600, To = 300.f, cp = 2000;
    float Rlow = 50.f, Rhigh = 500.f;

    uint UUID_dyn = context_dyn.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1));
    context_dyn.setPrimitiveData(UUID_dyn, "radiation_flux_SW", Rlow);
    context_dyn.setPrimitiveData(UUID_dyn, "temperature", To);
    context_dyn.setPrimitiveData(UUID_dyn, "heat_capacity", cp);
    context_dyn.setPrimitiveData(UUID_dyn, "twosided_flag", uint(0));
    context_dyn.setPrimitiveData(UUID_dyn, "emissivity_SW", 0.f);

    EnergyBalanceModel energybalance_dyn(&context_dyn);
    energybalance_dyn.disableMessages();
    energybalance_dyn.addRadiationBand("SW");

    std::vector<float> temperature_dyn;
    int N = round(Tfinal / dt);
    for (int t = 0; t < N; t++) {
        if (t > 0.5f * N) {
            context_dyn.setPrimitiveData(UUID_dyn, "radiation_flux_SW", Rhigh);
        }
        DOCTEST_CHECK_NOTHROW(energybalance_dyn.run(dt));

        float temp;
        DOCTEST_CHECK_NOTHROW(context_dyn.getPrimitiveData(UUID_dyn, "temperature", temp));
        temperature_dyn.push_back(temp);
    }

    DOCTEST_CHECK(!temperature_dyn.empty());
}

#ifdef HELIOS_CUDA_AVAILABLE
DOCTEST_TEST_CASE("EnergyBalanceModel GPU vs CPU Consistency") {
    Context context_gpu_cpu;
    uint UUID_gpu_cpu = context_gpu_cpu.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1));

    context_gpu_cpu.setPrimitiveData(UUID_gpu_cpu, "radiation_flux_SW", 400.f);
    context_gpu_cpu.setPrimitiveData(UUID_gpu_cpu, "air_temperature", 300.f);
    context_gpu_cpu.setPrimitiveData(UUID_gpu_cpu, "air_humidity", 0.5f);
    context_gpu_cpu.setPrimitiveData(UUID_gpu_cpu, "moisture_conductance", 0.1f);

    EnergyBalanceModel model_gpu_cpu(&context_gpu_cpu);
    model_gpu_cpu.disableMessages();
    model_gpu_cpu.addRadiationBand("SW");

    // Check if GPU is available
    bool gpu_available = model_gpu_cpu.isGPUAccelerationEnabled();
    if (!gpu_available) {
        DOCTEST_WARN("GPU not available - skipping GPU vs CPU comparison test");
        return;
    }

    // Run with GPU
    DOCTEST_CHECK_NOTHROW(model_gpu_cpu.run());
    float T_gpu;
    DOCTEST_CHECK_NOTHROW(context_gpu_cpu.getPrimitiveData(UUID_gpu_cpu, "temperature", T_gpu));

    // Run with CPU
    model_gpu_cpu.disableGPUAcceleration();
    DOCTEST_CHECK(model_gpu_cpu.isGPUAccelerationEnabled() == false);
    DOCTEST_CHECK_NOTHROW(model_gpu_cpu.run());
    float T_cpu;
    DOCTEST_CHECK_NOTHROW(context_gpu_cpu.getPrimitiveData(UUID_gpu_cpu, "temperature", T_cpu));

    // Verify GPU and CPU give same result (within floating-point precision)
    DOCTEST_CHECK(T_cpu == doctest::Approx(T_gpu).epsilon(1e-4));
}
#endif

#ifdef HELIOS_CUDA_AVAILABLE
namespace {
    //! Run a callable and return everything written to the process's standard output while it ran
    /**
     * Unlike capture_cout, which swaps the buffer of std::cout, this redirects file descriptor 1 itself, so it also captures
     * printf() from the host and from CUDA kernels (whose output is flushed to standard output when the device synchronizes).
     */
    template<typename Callable>
    std::string captureStandardOutputDescriptor(Callable &&callable) {
        std::cout.flush();
        std::fflush(stdout);
        FILE *capture_file = std::tmpfile();
        DOCTEST_REQUIRE(capture_file != nullptr);
        const int saved_stdout = HELIOS_TEST_DUP(1);
        DOCTEST_REQUIRE(saved_stdout >= 0);
        HELIOS_TEST_DUP2(fileno(capture_file), 1);
        callable();
        std::cout.flush();
        std::fflush(stdout);
        HELIOS_TEST_DUP2(saved_stdout, 1);
        HELIOS_TEST_CLOSE(saved_stdout);

        std::string captured;
        std::rewind(capture_file);
        char buffer[4096];
        size_t bytes_read;
        while ((bytes_read = std::fread(buffer, 1, sizeof(buffer), capture_file)) > 0) {
            captured.append(buffer, bytes_read);
        }
        std::fclose(capture_file);
        return captured;
    }

    //! Number of times \p pattern occurs in \p text
    size_t countOccurrences(const std::string &text, const std::string &pattern) {
        size_t count = 0;
        for (size_t position = text.find(pattern); position != std::string::npos; position = text.find(pattern, position + pattern.size())) {
            count++;
        }
        return count;
    }
} // namespace

DOCTEST_TEST_CASE("EnergyBalanceModel GPU and CPU solvers agree over varied surfaces") {
    // The GPU and CPU solve the same surface energy balance; over surfaces spanning radiation loads, conductances, emissivities,
    // one- and two-sided faces and storage, their temperatures must agree to within the solver tolerance.
    Context context;
    std::vector<uint> UUIDs;
    for (int i = 0; i < 2000; i++) {
        const uint UUID = context.addPatch(make_vec3(float(i), 0, 0), make_vec2(1, 1));
        context.setPrimitiveData(UUID, "radiation_flux_SW", 50.f + 0.5f * float(i % 1500));
        context.setPrimitiveData(UUID, "air_temperature", 280.f + float(i % 40));
        context.setPrimitiveData(UUID, "air_humidity", 0.2f + 0.0003f * float(i % 2000));
        context.setPrimitiveData(UUID, "moisture_conductance", (i % 5 == 0) ? 0.f : 0.01f * float(1 + i % 50));
        context.setPrimitiveData(UUID, "emissivity_SW", 0.8f + 0.0001f * float(i % 2000));
        context.setPrimitiveData(UUID, "boundarylayer_conductance", 0.1f + 0.02f * float(i % 100));
        context.setPrimitiveData(UUID, "twosided_flag", uint(i % 2));
        context.setPrimitiveData(UUID, "heat_capacity", (i % 3 == 0) ? 0.f : 2000.f);
        context.setPrimitiveData(UUID, "temperature", 290.f + float(i % 30));
        UUIDs.push_back(UUID);
    }
    auto readTemperatures = [&]() {
        std::vector<float> temperatures(UUIDs.size());
        for (size_t p = 0; p < UUIDs.size(); p++) {
            context.getPrimitiveData(UUIDs[p], "temperature", temperatures[p]);
        }
        return temperatures;
    };
    const std::vector<float> initial_temperatures = readTemperatures();

    EnergyBalanceModel model(&context);
    model.disableMessages();
    model.addRadiationBand("SW");
    if (!model.isGPUAccelerationEnabled()) {
        helios::requireGPUOrFail("EnergyBalanceModel GPU and CPU solvers agree over varied surfaces needs a usable CUDA device.");
        DOCTEST_MESSAGE("SKIPPED (no usable CUDA device): EnergyBalanceModel GPU and CPU solvers agree over varied surfaces");
        return;
    }

    model.run(60.f);
    const std::vector<float> gpu_temperatures = readTemperatures();

    context.setPrimitiveData(UUIDs, "temperature", initial_temperatures);
    model.disableGPUAcceleration();
    model.run(60.f);
    const std::vector<float> cpu_temperatures = readTemperatures();

    DOCTEST_REQUIRE(gpu_temperatures.size() == cpu_temperatures.size());
    size_t mismatches = 0;
    float largest_difference = 0.f;
    for (size_t p = 0; p < gpu_temperatures.size(); p++) {
        const float difference = std::fabs(gpu_temperatures[p] - cpu_temperatures[p]);
        largest_difference = std::max(largest_difference, difference);
        if (difference > 1e-3f) {
            mismatches++;
        }
    }
    DOCTEST_INFO("largest GPU-CPU temperature difference " << largest_difference << " K");
    DOCTEST_CHECK(mismatches == 0);
}

DOCTEST_TEST_CASE("EnergyBalanceModel GPU solver reports non-convergence once, and only with messages enabled") {
    // A radiation load of 3e5 W/m^2 on surfaces with no moisture conductance drives the secant solve to tens of thousands of kelvin
    // without converging in its iteration limit. The CPU solver reports this as one summary line when messages are enabled; the GPU
    // solver must do the same, rather than print one line per primitive whatever the message setting.
    const int surface_count = 50;
    Context context;
    std::vector<uint> UUIDs;
    for (int i = 0; i < surface_count; i++) {
        UUIDs.push_back(context.addPatch(make_vec3(float(i), 0, 0), make_vec2(1, 1)));
    }
    context.setPrimitiveData(UUIDs, "radiation_flux_SW", 3e5f);
    context.setPrimitiveData(UUIDs, "air_temperature", 300.f);
    context.setPrimitiveData(UUIDs, "moisture_conductance", 0.f);
    context.setPrimitiveData(UUIDs, "temperature", 300.f);

    EnergyBalanceModel model(&context);
    model.disableMessages();
    model.addRadiationBand("SW");
    if (!model.isGPUAccelerationEnabled()) {
        helios::requireGPUOrFail("EnergyBalanceModel GPU non-convergence reporting needs a usable CUDA device.");
        DOCTEST_MESSAGE("SKIPPED (no usable CUDA device): EnergyBalanceModel GPU non-convergence reporting");
        return;
    }

    const std::string summary_line = "Energy balance did not converge for " + std::to_string(surface_count) + " primitives.";

    const std::string gpu_quiet_output = captureStandardOutputDescriptor([&] { model.run(); });
    context.setPrimitiveData(UUIDs, "temperature", 300.f);

    std::string gpu_verbose_output = captureStandardOutputDescriptor([&] {
        model.enableMessages();
        model.run();
        model.disableMessages();
    });
    context.setPrimitiveData(UUIDs, "temperature", 300.f);

    model.disableGPUAcceleration();
    std::string cpu_verbose_output = captureStandardOutputDescriptor([&] {
        model.enableMessages();
        model.run();
        model.disableMessages();
    });

    DOCTEST_INFO("GPU output with messages disabled:\n" << gpu_quiet_output.substr(0, 2000));
    DOCTEST_CHECK(countOccurrences(cpu_verbose_output, summary_line) == 1); // the input really does not converge
    DOCTEST_CHECK(gpu_quiet_output.find("did not converge") == std::string::npos);
    DOCTEST_CHECK(countOccurrences(gpu_verbose_output, "did not converge") == 1);
    DOCTEST_CHECK(countOccurrences(gpu_verbose_output, summary_line) == 1);
}
#endif

DOCTEST_TEST_CASE("EnergyBalanceModel - Default value warnings") {

    DOCTEST_SUBCASE("Missing air_temperature triggers warning") {
        Context context;
        uint UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1));

        // Set only radiation, leave air_temperature unset
        context.setPrimitiveData(UUID, "radiation_flux_LW", 400.f);

        // Capture cout to check warnings - must go out of scope before assertions
        std::string output;
        {
            capture_cout capture;
            EnergyBalanceModel model(&context);
            model.addRadiationBand("LW");
            model.run();
            output = capture.get_captured_output();
        }
        DOCTEST_CHECK(output.find("missing_air_temperature") != std::string::npos);
        DOCTEST_CHECK(output.find("WARNING:") != std::string::npos);
        DOCTEST_CHECK(output.find("instance") != std::string::npos); // singular for 1 primitive
    }

    DOCTEST_SUBCASE("Missing wind_speed triggers warning") {
        Context context;
        uint UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1));

        context.setPrimitiveData(UUID, "radiation_flux_LW", 400.f);
        context.setPrimitiveData(UUID, "air_temperature", 300.f);
        // Leave wind_speed and boundarylayer_conductance unset

        std::string output;
        {
            capture_cout capture;
            EnergyBalanceModel model(&context);
            model.addRadiationBand("LW");
            model.run();
            output = capture.get_captured_output();
        }
        DOCTEST_CHECK(output.find("missing_wind_speed") != std::string::npos);
        DOCTEST_CHECK(output.find("WARNING:") != std::string::npos);
    }

    DOCTEST_SUBCASE("Missing air_humidity triggers warning") {
        Context context;
        uint UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1));

        context.setPrimitiveData(UUID, "radiation_flux_LW", 400.f);
        context.setPrimitiveData(UUID, "air_temperature", 300.f);
        // Leave air_humidity unset

        std::string output;
        {
            capture_cout capture;
            EnergyBalanceModel model(&context);
            model.addRadiationBand("LW");
            model.run();
            output = capture.get_captured_output();
        }
        DOCTEST_CHECK(output.find("missing_air_humidity") != std::string::npos);
        DOCTEST_CHECK(output.find("WARNING:") != std::string::npos);
    }

    DOCTEST_SUBCASE("Missing surface temperature triggers warning") {
        Context context;
        uint UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1));

        context.setPrimitiveData(UUID, "radiation_flux_LW", 400.f);
        context.setPrimitiveData(UUID, "air_temperature", 300.f);
        // Leave temperature unset

        std::string output;
        {
            capture_cout capture;
            EnergyBalanceModel model(&context);
            model.addRadiationBand("LW");
            model.run();
            output = capture.get_captured_output();
        }
        DOCTEST_CHECK(output.find("missing_surface_temperature") != std::string::npos);
        DOCTEST_CHECK(output.find("WARNING:") != std::string::npos);
    }

    DOCTEST_SUBCASE("Missing emissivity triggers warning") {
        Context context;
        uint UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1));

        context.setPrimitiveData(UUID, "radiation_flux_LW", 400.f);
        context.setPrimitiveData(UUID, "air_temperature", 300.f);
        // Leave emissivity_LW unset (will default to 1.0)

        std::string output;
        {
            capture_cout capture;
            EnergyBalanceModel model(&context);
            model.addRadiationBand("LW");
            model.run();
            output = capture.get_captured_output();
        }
        DOCTEST_CHECK(output.find("missing_emissivity") != std::string::npos);
        DOCTEST_CHECK(output.find("WARNING:") != std::string::npos);
    }

    DOCTEST_SUBCASE("Inputs that are out of range or not finite are errors, with messages on or off") {
        // Each of these used to be replaced by a default value (or, for a non-finite result, by 300 K) and the run continued
        auto run_with = [](const std::string &label, float value, bool messages) {
            Context context;
            uint UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1));
            context.setPrimitiveData(UUID, "radiation_flux_LW", 400.f);
            context.setPrimitiveData(UUID, "air_temperature", 300.f);
            context.setPrimitiveData(UUID, label.c_str(), value);
            capture_cout capture;
            EnergyBalanceModel model(&context);
            if (!messages) {
                model.disableMessages();
            }
            model.addRadiationBand("LW");
            model.run();
        };
        const float not_a_number = std::numeric_limits<float>::quiet_NaN();
        for (bool messages: {true, false}) {
            DOCTEST_CAPTURE(messages);
            DOCTEST_CHECK_THROWS(run_with("air_temperature", 25.f, messages)); // likely Celsius
            DOCTEST_CHECK_THROWS(run_with("air_temperature", not_a_number, messages));
            DOCTEST_CHECK_THROWS(run_with("air_humidity", 1.5f, messages));
            DOCTEST_CHECK_THROWS(run_with("air_humidity", 90.f, messages)); // percent
            DOCTEST_CHECK_THROWS(run_with("air_humidity", -0.1f, messages));
            DOCTEST_CHECK_THROWS(run_with("air_humidity", not_a_number, messages));
            DOCTEST_CHECK_THROWS(run_with("air_pressure", 101.f, messages)); // kPa
            DOCTEST_CHECK_THROWS(run_with("air_pressure", not_a_number, messages));
            DOCTEST_CHECK_THROWS(run_with("radiation_flux_LW", not_a_number, messages));
            DOCTEST_CHECK_NOTHROW(run_with("air_temperature", 245.f, messages)); // a cold winter night, -28 C
            DOCTEST_CHECK_NOTHROW(run_with("air_temperature", 190.f, messages)); // near the coldest air temperature measured on Earth, -89 C
            DOCTEST_CHECK_NOTHROW(run_with("air_humidity", 0.5f, messages));
            DOCTEST_CHECK_NOTHROW(run_with("air_pressure", 85000.f, messages));
        }
    }

    DOCTEST_SUBCASE("Messages can be disabled") {
        Context context;
        uint UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1));

        context.setPrimitiveData(UUID, "radiation_flux_LW", 400.f);
        // Leave air_temperature unset

        std::string output;
        {
            capture_cout capture;
            EnergyBalanceModel model(&context);
            model.disableMessages();
            model.addRadiationBand("LW");
            model.run();
            output = capture.get_captured_output();
        }
        // Should produce no warnings
        DOCTEST_CHECK(output.find("WARNING:") == std::string::npos);
    }

    DOCTEST_SUBCASE("Multiple missing parameters produce aggregated warnings") {
        Context context;
        std::vector<uint> UUIDs;
        // Create 10 primitives with missing parameters
        for (int i = 0; i < 10; i++) {
            uint UUID = context.addPatch(make_vec3(i, 0, 0), make_vec2(1, 1));
            UUIDs.push_back(UUID);
            context.setPrimitiveData(UUID, "radiation_flux_LW", 400.f);
            // Leave air_temperature, wind_speed, air_humidity unset
        }

        std::string output;
        {
            capture_cout capture;
            EnergyBalanceModel model(&context);
            model.addRadiationBand("LW");
            model.run();
            output = capture.get_captured_output();
        }

        // Should have warnings for missing parameters
        DOCTEST_CHECK(output.find("missing_air_temperature") != std::string::npos);
        DOCTEST_CHECK(output.find("missing_wind_speed") != std::string::npos);
        DOCTEST_CHECK(output.find("missing_air_humidity") != std::string::npos);

        // Should show counts (10 instances for each)
        DOCTEST_CHECK(output.find("10 instances") != std::string::npos);

        // Should NOT show individual example messages (compact mode)
        DOCTEST_CHECK(output.find("(showing first") == std::string::npos);
    }
}

DOCTEST_TEST_CASE("EnergyBalanceModel initial temperature guess equal to internal second guess") {
    // Regression test: the secant solver uses a hardcoded second initial guess of 400 K. When the
    // user-supplied initial 'temperature' equals that value, the two initial guesses produce identical
    // residuals, the solver's degenerate-case branch is taken on the first iteration, and (on the buggy
    // code) the uninitialized result variable is written back as the surface temperature.
    Context context;
    uint UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1));

    float Teq = 350.f; // Purely radiative equilibrium temperature (gH = 0 => no sensible/latent flux)
    context.setPrimitiveData(UUID, "radiation_flux_LW", float(2.f * 5.67e-8 * pow(Teq, 4)));
    context.setPrimitiveData(UUID, "air_temperature", 300.f);
    context.setPrimitiveData(UUID, "boundarylayer_conductance", 0.f); // gH = 0
    context.setPrimitiveData(UUID, "temperature", 400.f); // Collides with the internal second guess

    EnergyBalanceModel model(&context);
    model.disableMessages();
    model.addRadiationBand("LW");
    DOCTEST_CHECK_NOTHROW(model.run());

    float T;
    DOCTEST_CHECK_NOTHROW(context.getPrimitiveData(UUID, "temperature", T));
    DOCTEST_CHECK(std::isfinite(T));
    DOCTEST_CHECK(T == doctest::Approx(Teq).epsilon(err_tol));
}

DOCTEST_TEST_CASE("EnergyBalanceModel zero boundary-layer conductance with stomatal conductance") {
    // Regression test: with gH = 0 (e.g. zero wind) and a nonzero moisture conductance on a surface
    // whose stomatal sidedness is zero, the total moisture conductance expression evaluates 0/0. The
    // buggy guard only caught the gH == 0 && gS == 0 case, so latent_flux was written as NaN.
    Context context;
    uint UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1));

    context.setPrimitiveData(UUID, "radiation_flux_LW", 400.f);
    context.setPrimitiveData(UUID, "air_temperature", 300.f);
    context.setPrimitiveData(UUID, "boundarylayer_conductance", 0.f); // gH = 0
    context.setPrimitiveData(UUID, "moisture_conductance", 0.1f); // gS > 0
    // stomatal_sidedness left unset -> defaults to 0 -> 0/0 in the buggy conductance expression

    EnergyBalanceModel model(&context);
    model.disableMessages();
    model.addRadiationBand("LW");
    DOCTEST_CHECK_NOTHROW(model.run());

    float latent_flux, T;
    DOCTEST_CHECK_NOTHROW(context.getPrimitiveData(UUID, "latent_flux", latent_flux));
    DOCTEST_CHECK_NOTHROW(context.getPrimitiveData(UUID, "temperature", T));
    DOCTEST_CHECK(std::isfinite(latent_flux));
    DOCTEST_CHECK(latent_flux == doctest::Approx(0.0f)); // No boundary-layer conductance => no vapor transport
    DOCTEST_CHECK(std::isfinite(T));
}

DOCTEST_TEST_CASE("EnergyBalanceModel moisture conductance uses the per-face boundary-layer conductance") {
    // Regression test: "boundarylayer_conductance" (gH) of a two-sided primitive is summed over both faces, but vapor
    // leaving one face only crosses that face's boundary layer, 1.08*gH/2. The buggy expression put the full 1.08*gH in
    // series with each face's share of the stomatal conductance, overestimating the total moisture conductance gM by
    // ~19% for a hypostomatous leaf and ~10% for an amphistomatous one at the conductances used here.
    //
    // The effective gM is recovered from the reported latent flux and solved surface temperature, and compared with the
    // analytic series combination of each face's stomatal and boundary-layer conductances.
    const float gH = 1.2f;
    const float gS = 0.3f;
    const float Ta = 300.f;
    const float air_humidity = 0.5f;
    const float pressure = 101000.f;

    auto effectiveMoistureConductance = [&](uint twosided_flag, float boundarylayer_conductance, float stomatal_sidedness) {
        Context context;
        uint UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1));
        context.setPrimitiveData(UUID, "twosided_flag", twosided_flag);
        context.setPrimitiveData(UUID, "radiation_flux_SW", 400.f);
        context.setPrimitiveData(UUID, "radiation_flux_LW", float(2.f * 5.67e-8 * pow(Ta, 4)));
        context.setPrimitiveData(UUID, "air_temperature", Ta);
        context.setPrimitiveData(UUID, "air_humidity", air_humidity);
        context.setPrimitiveData(UUID, "air_pressure", pressure);
        context.setPrimitiveData(UUID, "boundarylayer_conductance", boundarylayer_conductance);
        context.setPrimitiveData(UUID, "moisture_conductance", gS);
        context.setPrimitiveData(UUID, "stomatal_sidedness", stomatal_sidedness);

        EnergyBalanceModel model(&context);
        model.disableMessages();
        model.addRadiationBand("SW");
        model.addRadiationBand("LW");
        model.run();

        float latent_flux, T;
        context.getPrimitiveData(UUID, "latent_flux", latent_flux);
        context.getPrimitiveData(UUID, "temperature", T);
        return latent_flux * pressure / (lambda_mol * (esat_Pa(T) - air_humidity * esat_Pa(Ta)));
    };

    // Series combination of the boundary-layer conductance to vapor of one face (gbv) with a stomatal conductance (gs).
    auto series = [](float gbv, float gs) { return gbv * gs / (gbv + gs); };

    const float gbv_face = 1.08f * gH / 2.f;

    // Hypostomatous two-sided leaf: all vapor leaves through one face.
    const float gM_hypo = effectiveMoistureConductance(1, gH, 0.f);
    DOCTEST_CHECK(std::fabs(gM_hypo - series(gbv_face, gS)) < 0.01f * series(gbv_face, gS));

    // Amphistomatous two-sided leaf: half the stomatal conductance on each face.
    const float gM_amphi = effectiveMoistureConductance(1, gH, 0.5f);
    DOCTEST_CHECK(std::fabs(gM_amphi - 2.f * series(gbv_face, 0.5f * gS)) < 0.01f * 2.f * series(gbv_face, 0.5f * gS));

    // A one-sided primitive's conductance is that of its single face, so it already had the per-face value.
    const float gM_onesided = effectiveMoistureConductance(0, gH / 2.f, 0.f);
    DOCTEST_CHECK(std::fabs(gM_onesided - series(gbv_face, gS)) < 0.01f * series(gbv_face, gS));
}

DOCTEST_TEST_CASE("EnergyBalanceModel uses per-face boundary-layer conductances to water vapor") {
    // The boundary-layer conductance plug-in writes the conductance to water vapor of each face, which can differ between the faces (e.g. the windward and leeward face of a leaf). Vapor leaving a face crosses that
    // face's boundary layer, and "stomatal_sidedness" is the fraction of the stomata on the front face. The effective gM is recovered from the reported latent flux and solved surface temperature.
    const float gS = 0.3f;
    const float gbv_front = 2.f;
    const float gbv_back = 0.2f;
    const float Ta = 300.f;
    const float air_humidity = 0.5f;
    const float pressure = 101000.f;

    auto effectiveMoistureConductance = [&](uint twosided_flag, float stomatal_sidedness) {
        Context context;
        uint UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1));
        context.setPrimitiveData(UUID, "twosided_flag", twosided_flag);
        context.setPrimitiveData(UUID, "radiation_flux_SW", 400.f);
        context.setPrimitiveData(UUID, "radiation_flux_LW", float(2.f * 5.67e-8 * pow(Ta, 4)));
        context.setPrimitiveData(UUID, "air_temperature", Ta);
        context.setPrimitiveData(UUID, "air_humidity", air_humidity);
        context.setPrimitiveData(UUID, "air_pressure", pressure);
        context.setPrimitiveData(UUID, "boundarylayer_conductance", (gbv_front + gbv_back) / 1.08f);
        context.setPrimitiveData(UUID, "boundarylayer_conductance_vapor_front", gbv_front);
        context.setPrimitiveData(UUID, "boundarylayer_conductance_vapor_back", twosided_flag == 0 ? 0.f : gbv_back);
        context.setPrimitiveData(UUID, "moisture_conductance", gS);
        context.setPrimitiveData(UUID, "stomatal_sidedness", stomatal_sidedness);

        EnergyBalanceModel model(&context);
        model.disableMessages();
        model.addRadiationBand("SW");
        model.addRadiationBand("LW");
        model.run();

        float latent_flux, T;
        context.getPrimitiveData(UUID, "latent_flux", latent_flux);
        context.getPrimitiveData(UUID, "temperature", T);
        return latent_flux * pressure / (lambda_mol * (esat_Pa(T) - air_humidity * esat_Pa(Ta)));
    };

    auto series = [](float gbv, float gs) { return gbv * gs / (gbv + gs); };

    // all stomata on the front face, and all on the back face
    const float gM_front = effectiveMoistureConductance(1, 1.f);
    DOCTEST_CHECK(gM_front == doctest::Approx(series(gbv_front, gS)).epsilon(0.01).scale(0));
    const float gM_back = effectiveMoistureConductance(1, 0.f);
    DOCTEST_CHECK(gM_back == doctest::Approx(series(gbv_back, gS)).epsilon(0.01).scale(0));

    // amphistomatous leaf: half the stomatal conductance on each face, each in series with its own boundary layer
    const float gM_amphi = effectiveMoistureConductance(1, 0.5f);
    DOCTEST_CHECK(gM_amphi == doctest::Approx(series(gbv_front, 0.5f * gS) + series(gbv_back, 0.5f * gS)).epsilon(0.01).scale(0));

    // a one-sided primitive exchanges vapor through its front face only
    const float gM_onesided = effectiveMoistureConductance(0, 0.f);
    DOCTEST_CHECK(gM_onesided == doctest::Approx(series(gbv_front, gS)).epsilon(0.01).scale(0));
}

DOCTEST_TEST_CASE("EnergyBalanceModel single emission-enabled band selects its emissivity") {
    // When the RadiationModel records emission-enabled state, thermal emission must use the emissivity of
    // the single emission-enabled band (here LW, emissivity 0.8) and ignore other bands' emissivities.
    Context context;
    uint UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1));

    float R = 500.f;
    context.setPrimitiveData(UUID, "radiation_flux_LW", R);
    context.setPrimitiveData(UUID, "radiation_flux_SW", 0.f);
    context.setPrimitiveData(UUID, "air_temperature", 300.f);
    context.setPrimitiveData(UUID, "boundarylayer_conductance", 0.f); // gH = 0 => pure radiative equilibrium
    context.setPrimitiveData(UUID, "emissivity_LW", 0.8f);
    context.setPrimitiveData(UUID, "emissivity_SW", 0.4f);
    context.setGlobalData("emission_enabled_LW", uint(1)); // Simulates a radiation run: emission only on LW
    context.setGlobalData("emission_enabled_SW", uint(0));

    std::string output;
    {
        capture_cout capture;
        EnergyBalanceModel model(&context);
        model.addRadiationBand("LW");
        model.addRadiationBand("SW");
        model.run();
        output = capture.get_captured_output();
    }

    float T;
    DOCTEST_CHECK_NOTHROW(context.getPrimitiveData(UUID, "temperature", T));
    // Pure radiative equilibrium: R = Nsides * eps * sigma * T^4, with Nsides = 2 and eps = 0.8 (the LW band)
    float T_expected = float(pow(R / (2.f * 0.8f * 5.67e-8f), 0.25));
    DOCTEST_CHECK(T == doctest::Approx(T_expected).epsilon(err_tol));
    DOCTEST_CHECK(output.find("multiple_emission_bands") == std::string::npos);
}

DOCTEST_TEST_CASE("EnergyBalanceModel reads the emissivity from a named material") {
    // The emissivity may be set once on a material instead of on every primitive, and the material's value takes precedence over the primitive's, as in the RadiationModel
    for (bool also_on_primitive: {false, true}) {
        DOCTEST_CAPTURE(also_on_primitive);
        for (bool emission_info: {true, false}) {
            DOCTEST_CAPTURE(emission_info);
            Context context;
            uint UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1));
            const float R = 500.f;
            context.setPrimitiveData(UUID, "radiation_flux_LW", R);
            context.setPrimitiveData(UUID, "air_temperature", 300.f);
            context.setPrimitiveData(UUID, "boundarylayer_conductance", 0.f); // gH = 0 => pure radiative equilibrium
            context.addMaterial("eb_leaf");
            context.setMaterialData("eb_leaf", "emissivity_LW", 0.8f);
            context.assignMaterialToPrimitive(UUID, "eb_leaf");
            if (also_on_primitive) {
                context.setPrimitiveData(UUID, "emissivity_LW", 0.5f);
            }
            if (emission_info) {
                context.setGlobalData("emission_enabled_LW", uint(1));
            }

            EnergyBalanceModel model(&context);
            model.disableMessages();
            model.addRadiationBand("LW");
            model.run();

            float T;
            context.getPrimitiveData(UUID, "temperature", T);
            const float T_expected = float(pow(R / (2.f * 0.8f * 5.67e-8f), 0.25));
            DOCTEST_CHECK(T == doctest::Approx(T_expected).epsilon(err_tol));
        }
    }
}

DOCTEST_TEST_CASE("EnergyBalanceModel emission band without scattering emits as a blackbody") {
    // With a scattering depth of 0, the RadiationModel treats surfaces as black in an emission band and emits sigma*T^4 regardless of "emissivity_<band>", so the energy balance must also use an emissivity of 1.
    Context context;
    uint UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1));

    float R = 500.f;
    context.setPrimitiveData(UUID, "radiation_flux_LW", R);
    context.setPrimitiveData(UUID, "air_temperature", 300.f);
    context.setPrimitiveData(UUID, "boundarylayer_conductance", 0.f); // gH = 0 => pure radiative equilibrium
    context.setPrimitiveData(UUID, "emissivity_LW", 0.8f);
    // Simulates a radiation run with emission enabled and scattering disabled in the LW band
    context.setGlobalData("emission_enabled_LW", uint(1));
    context.setGlobalData("scattering_depth_LW", uint(0));

    {
        capture_cout capture;
        EnergyBalanceModel model(&context);
        model.addRadiationBand("LW");
        model.run();
    }

    float T;
    DOCTEST_CHECK_NOTHROW(context.getPrimitiveData(UUID, "temperature", T));
    // Pure radiative equilibrium: R = Nsides * sigma * T^4, with Nsides = 2 and eps = 1
    float T_expected = float(pow(R / (2.f * 5.67e-8f), 0.25));
    DOCTEST_CHECK(T == doctest::Approx(T_expected).epsilon(err_tol));

    // With scattering enabled, the band's emissivity is used
    context.setGlobalData("scattering_depth_LW", uint(1));
    {
        capture_cout capture;
        EnergyBalanceModel model(&context);
        model.addRadiationBand("LW");
        model.run();
    }
    DOCTEST_CHECK_NOTHROW(context.getPrimitiveData(UUID, "temperature", T));
    T_expected = float(pow(R / (2.f * 0.8f * 5.67e-8f), 0.25));
    DOCTEST_CHECK(T == doctest::Approx(T_expected).epsilon(err_tol));
}

DOCTEST_TEST_CASE("EnergyBalanceModel emission bands with wavelength bounds emit their share of the blackbody spectrum") {
    // The thermal spectrum is split between two emission bands with different emissivities, as for a surface whose emissivity varies with wavelength. The RadiationModel emits eps_b * sigma * T^4 times the blackbody fraction
    // F_b(T) of each band, so the energy balance must emit sigma * T^4 * sum_b(eps_b * F_b(T)) rather than the broadband emission of a single band.
    Context context;
    uint UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1));

    const float T_equilibrium = 300.f;
    const vec2 bounds_short = make_vec2(0, 8000);
    const vec2 bounds_long = make_vec2(8000, 1e6);
    const float emissivity_short = 0.6f;
    const float emissivity_long = 0.95f;
    const float effective_emissivity = emissivity_short * blackbodyBandFraction(bounds_short.x, bounds_short.y, T_equilibrium) + emissivity_long * blackbodyBandFraction(bounds_long.x, bounds_long.y, T_equilibrium);

    // Absorbed radiation that balances the emission of both faces at T_equilibrium, with no sensible or latent exchange
    const float R = 2.f * effective_emissivity * 5.67e-8f * powf(T_equilibrium, 4);
    context.setPrimitiveData(UUID, "radiation_flux_LW_short", 0.f);
    context.setPrimitiveData(UUID, "radiation_flux_LW_long", R);
    context.setPrimitiveData(UUID, "temperature", T_equilibrium);
    context.setPrimitiveData(UUID, "air_temperature", T_equilibrium);
    context.setPrimitiveData(UUID, "boundarylayer_conductance", 0.f);
    context.setPrimitiveData(UUID, "emissivity_LW_short", emissivity_short);
    context.setPrimitiveData(UUID, "emissivity_LW_long", emissivity_long);
    // Simulates a radiation run with emission enabled in both bounded bands
    context.setGlobalData("emission_enabled_LW_short", uint(1));
    context.setGlobalData("emission_enabled_LW_long", uint(1));
    context.setGlobalData("wavelength_bounds_LW_short", bounds_short);
    context.setGlobalData("wavelength_bounds_LW_long", bounds_long);

    std::string output;
    {
        capture_cout capture;
        EnergyBalanceModel model(&context);
        model.addRadiationBand({"LW_short", "LW_long"});
        model.run();
        output = capture.get_captured_output();
    }

    float T;
    DOCTEST_CHECK_NOTHROW(context.getPrimitiveData(UUID, "temperature", T));
    DOCTEST_CHECK(T == doctest::Approx(T_equilibrium).epsilon(err_tol));
    DOCTEST_CHECK(output.find("multiple_emission") == std::string::npos);
}

DOCTEST_TEST_CASE("EnergyBalanceModel emission bands must account for the blackbody spectrum once") {
    // The energy balance emits only what its emission bands emit in the RadiationModel, so those bands must together cover the blackbody spectrum, and cover it only once.
    auto runWithEmissionBands = [](const std::vector<std::string> &bands, const std::vector<vec2> &bounds) {
        Context context;
        uint UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1));
        context.setPrimitiveData(UUID, "air_temperature", 300.f);
        for (size_t b = 0; b < bands.size(); b++) {
            context.setPrimitiveData(UUID, ("radiation_flux_" + bands.at(b)).c_str(), 100.f);
            context.setGlobalData(("emission_enabled_" + bands.at(b)).c_str(), uint(1));
            // A zero vec2 marks a band without wavelength bounds
            if (bounds.at(b).x != 0.f || bounds.at(b).y != 0.f) {
                context.setGlobalData(("wavelength_bounds_" + bands.at(b)).c_str(), bounds.at(b));
            }
        }
        capture_cout capture;
        EnergyBalanceModel model(&context);
        model.addRadiationBand(bands);
        model.run();
    };

    // A single 8-14 um thermal camera band holds only about 38% of the emission at 300 K
    DOCTEST_CHECK_THROWS_WITH_AS(runWithEmissionBands({"thermal"}, {make_vec2(8000, 14000)}), doctest::Contains("blackbody"), std::runtime_error);
    // A broadband band and a thermal camera band both emitting count the 8-14 um emission twice
    DOCTEST_CHECK_THROWS_WITH_AS(runWithEmissionBands({"LW", "thermal"}, {make_vec2(0, 0), make_vec2(8000, 14000)}), doctest::Contains("blackbody"), std::runtime_error);
    // Two broadband bands both emitting count all emission twice
    DOCTEST_CHECK_THROWS_WITH_AS(runWithEmissionBands({"LW", "LW2"}, {make_vec2(0, 0), make_vec2(0, 0)}), doctest::Contains("blackbody"), std::runtime_error);
    // Bounded bands that overlap count the shared wavelengths twice
    DOCTEST_CHECK_THROWS_WITH_AS(runWithEmissionBands({"LW_short", "LW_long"}, {make_vec2(0, 9000), make_vec2(8000, 1e6)}), doctest::Contains("overlap"), std::runtime_error);
    // Bounded bands that together cover the spectrum, and a bounded band covering nearly all of it, are accepted
    DOCTEST_CHECK_NOTHROW(runWithEmissionBands({"LW_short", "LW_long"}, {make_vec2(0, 8000), make_vec2(8000, 1e6)}));
    DOCTEST_CHECK_NOTHROW(runWithEmissionBands({"LW"}, {make_vec2(3000, 100000)}));
    // A broadband band together with a visible band that has emission enabled, which emits essentially nothing at 300 K, is accepted
    DOCTEST_CHECK_NOTHROW(runWithEmissionBands({"LW", "PAR"}, {make_vec2(0, 0), make_vec2(400, 700)}));
}

DOCTEST_TEST_CASE("EnergyBalanceModel emission band inputs that cannot be used raise an error") {
    // Builds a primitive in a single emitting band from 3 to 100 um, which holds nearly all of the emission at 300 K
    auto makeContext = [](Context &context, float temperature) {
        uint UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1));
        context.setPrimitiveData(UUID, "radiation_flux_LW", 400.f);
        context.setPrimitiveData(UUID, "air_temperature", 300.f);
        context.setPrimitiveData(UUID, "temperature", temperature);
        context.setGlobalData("emission_enabled_LW", uint(1));
        context.setGlobalData("wavelength_bounds_LW", make_vec2(3000, 100000));
    };
    auto runEnergyBalance = [](Context &context) {
        capture_cout capture;
        EnergyBalanceModel model(&context);
        model.addRadiationBand("LW");
        model.run();
    };

    // A surface temperature that is not a valid absolute temperature (e.g. given in Celsius, or a NaN) cannot be used to compute the band's share of the blackbody spectrum
    {
        Context context;
        makeContext(context, -5.f);
        DOCTEST_CHECK_THROWS_WITH_AS(runEnergyBalance(context), doctest::Contains("not a valid absolute temperature"), std::runtime_error);
    }
    {
        Context context;
        makeContext(context, std::numeric_limits<float>::quiet_NaN());
        DOCTEST_CHECK_THROWS_WITH_AS(runEnergyBalance(context), doctest::Contains("not a valid absolute temperature"), std::runtime_error);
    }
    // Emission global data of the wrong type was not written by the RadiationModel and would otherwise select a different emission model
    {
        Context context;
        makeContext(context, 300.f);
        context.setGlobalData("scattering_depth_LW", int(0));
        DOCTEST_CHECK_THROWS_WITH_AS(runEnergyBalance(context), doctest::Contains("scattering_depth_LW"), std::runtime_error);
    }
    {
        Context context;
        makeContext(context, 300.f);
        context.setGlobalData("emission_enabled_LW", int(1));
        DOCTEST_CHECK_THROWS_WITH_AS(runEnergyBalance(context), doctest::Contains("emission_enabled_LW"), std::runtime_error);
    }
    {
        Context context;
        makeContext(context, 300.f);
        context.setGlobalData("wavelength_bounds_LW", make_vec3(3000, 100000, 0));
        DOCTEST_CHECK_THROWS_WITH_AS(runEnergyBalance(context), doctest::Contains("wavelength_bounds_LW"), std::runtime_error);
    }
    // The same inputs with a valid temperature run
    {
        Context context;
        makeContext(context, 300.f);
        DOCTEST_CHECK_NOTHROW(runEnergyBalance(context));
    }
}

DOCTEST_TEST_CASE("EnergyBalanceModel emissivity defined on multiple bands without emission info warns") {
    // Backward-compatible fallback: when no emission-enabled information is available (radiation fluxes set
    // manually, no RadiationModel run), all bands are emissivity candidates. Defining emissivity on more
    // than one band is ambiguous and is warned about; the first band's value is used.
    Context context;
    uint UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1));

    context.setPrimitiveData(UUID, "radiation_flux_LW", 400.f);
    context.setPrimitiveData(UUID, "radiation_flux_SW", 300.f);
    context.setPrimitiveData(UUID, "air_temperature", 300.f);
    context.setPrimitiveData(UUID, "emissivity_LW", 0.95f);
    context.setPrimitiveData(UUID, "emissivity_SW", 0.5f);

    std::string output;
    {
        capture_cout capture;
        EnergyBalanceModel model(&context);
        model.addRadiationBand("LW");
        model.addRadiationBand("SW");
        model.run();
        output = capture.get_captured_output();
    }
    DOCTEST_CHECK(output.find("multiple_emissivity_bands") != std::string::npos);
}

int EnergyBalanceModel::selfTest(int argc, char **argv) {
    return helios::runDoctestWithValidation(argc, argv);
}

DOCTEST_TEST_CASE("EnergyBalanceModel surface humidity scales surface vapor pressure") {
    // Regression test: "surface_humidity" (f_s) must multiply the SURFACE saturation vapor pressure
    // e_s(T_s), not the air vapor pressure e_s(T_a)*h. The buggy form computed
    // (e_s(T_s) - e_s(T_a)*h*f_s), so drying the surface RAISED the vapor-pressure difference and
    // increased evaporation, which is backwards.
    //
    // Because surface_humidity defaults to 1, both forms agree at the default and the error was
    // invisible until a user set f_s < 1.
    //
    // The observable used here is the solved surface temperature, which is driven by the energy
    // balance residual where the bug lives. Drying the surface suppresses evaporation, so it must
    // remove evaporative cooling and WARM the surface. The buggy form cooled it instead:
    //   fixed  288.68 K -> 295.55 K (warms, correct)
    //   buggy  288.68 K -> 283.54 K (cools, backwards)
    Context context;
    uint UUID = context.addPatch(make_vec3(0, 0, 0), make_vec2(1, 1));

    context.setPrimitiveData(UUID, "air_temperature", 300.f);
    context.setPrimitiveData(UUID, "air_humidity", 0.5f);
    context.setPrimitiveData(UUID, "boundarylayer_conductance", 1.f);
    context.setPrimitiveData(UUID, "moisture_conductance", 1.f);
    context.setPrimitiveData(UUID, "radiation_flux_LW", 459.3f);

    EnergyBalanceModel model(&context);
    model.disableMessages();
    model.addRadiationBand("LW");

    // Saturated surface (f_s = 1, the default) -- unaffected by the fix.
    context.setPrimitiveData(UUID, "surface_humidity", 1.f);
    DOCTEST_CHECK_NOTHROW(model.run());
    float T_saturated;
    DOCTEST_CHECK_NOTHROW(context.getPrimitiveData(UUID, "temperature", T_saturated));

    // Dry surface (f_s = 0.2).
    context.setPrimitiveData(UUID, "surface_humidity", 0.2f);
    DOCTEST_CHECK_NOTHROW(model.run());
    float T_dry;
    DOCTEST_CHECK_NOTHROW(context.getPrimitiveData(UUID, "temperature", T_dry));

    DOCTEST_CHECK(std::isfinite(T_saturated));
    DOCTEST_CHECK(std::isfinite(T_dry));
    // A surface that cannot evaporate freely loses less latent heat and must be warmer, not cooler.
    DOCTEST_CHECK(T_dry > T_saturated);
    // Guard the magnitude too, so a merely-marginal difference cannot pass.
    DOCTEST_CHECK(T_dry - T_saturated > 1.f);
}

DOCTEST_TEST_CASE("EnergyBalanceModel duplicate UUIDs rejected") {
    // Results are written to the Context in parallel, so a primitive listed twice would be written by two threads at once.
    Context context;
    std::vector<uint> UUIDs;
    for (int i = 0; i < 4; i++) {
        UUIDs.push_back(context.addPatch(make_vec3(float(i), 0, 0), make_vec2(0.1f, 0.1f)));
    }
    context.setPrimitiveData(UUIDs, "radiation_flux_SW", 300.f);
    context.setPrimitiveData(UUIDs, "temperature", 300.f);

    EnergyBalanceModel model(&context);
    model.disableMessages();
    model.addRadiationBand("SW");

    std::vector<uint> UUIDs_duplicated = UUIDs;
    UUIDs_duplicated.push_back(UUIDs.at(2));
    std::string expected_message = "UUID " + std::to_string(UUIDs.at(2)) + " appears more than once";
    DOCTEST_CHECK_THROWS_WITH_AS(model.run(UUIDs_duplicated), doctest::Contains(expected_message.c_str()), std::runtime_error);
    DOCTEST_CHECK_THROWS_WITH_AS(model.run(UUIDs_duplicated, 60.f), doctest::Contains("appears more than once"), std::runtime_error);

    // The same primitives listed once must work.
    DOCTEST_CHECK_NOTHROW(model.run(UUIDs));
}

// ---- Canopy airspace model ---- //

//! Build a simple layered canopy of horizontal patches spanning a 1 m x 1 m ground area
/**
 * \param[in] context Context to add the canopy to.
 * \param[in] patches_per_layer Number of patches at each height level.
 * \param[in] num_levels Number of discrete height levels between the ground and the canopy top.
 * \param[in] canopy_height_m Height of the canopy top in meters.
 * \param[in] patch_size_m Edge length of each square patch in meters.
 * \return UUIDs of the canopy patches.
 */
static std::vector<uint> buildTestCanopy(Context &context, uint patches_per_layer, uint num_levels, float canopy_height_m, float patch_size_m) {
    std::vector<uint> UUIDs;
    for (uint level = 0; level < num_levels; level++) {
        // Distribute levels evenly through the canopy depth, keeping them strictly inside the canopy.
        float z = canopy_height_m * (float(level) + 0.5f) / float(num_levels);
        for (uint p = 0; p < patches_per_layer; p++) {
            float x = 0.1f * float(p);
            UUIDs.push_back(context.addPatch(make_vec3(x, 0, z), make_vec2(patch_size_m, patch_size_m)));
        }
    }
    return UUIDs;
}

DOCTEST_TEST_CASE("EnergyBalanceModel Canopy Airspace Argument Validation") {
    Context context;
    std::vector<uint> UUIDs = buildTestCanopy(context, 2, 2, 2.f, 0.1f);

    EnergyBalanceModel model(&context);
    model.disableMessages();

    // Empty canopy set is an error, since there would be nothing exchanging heat with the air.
    DOCTEST_CHECK_THROWS(model.enableCanopyAirspaceModel({}, {}, 2.f, 3.f, 2.f, 1));
    // Canopy height must be positive.
    DOCTEST_CHECK_THROWS(model.enableCanopyAirspaceModel(UUIDs, {}, 0.f, 3.f, 2.f, 1));
    // Reference height must be above the canopy top.
    DOCTEST_CHECK_THROWS(model.enableCanopyAirspaceModel(UUIDs, {}, 2.f, 2.f, 2.f, 1));
    DOCTEST_CHECK_THROWS(model.enableCanopyAirspaceModel(UUIDs, {}, 2.f, 1.f, 2.f, 1));
    // Leaf area index must be positive.
    DOCTEST_CHECK_THROWS(model.enableCanopyAirspaceModel(UUIDs, {}, 2.f, 3.f, 0.f, 1));
    // At least one layer is required.
    DOCTEST_CHECK_THROWS(model.enableCanopyAirspaceModel(UUIDs, {}, 2.f, 3.f, 2.f, 0));
    // A UUID that does not exist in the Context is an error.
    DOCTEST_CHECK_THROWS(model.enableCanopyAirspaceModel({999999}, {}, 2.f, 3.f, 2.f, 1));

    // Valid arguments must be accepted.
    DOCTEST_CHECK_NOTHROW(model.enableCanopyAirspaceModel(UUIDs, {}, 2.f, 3.f, 2.f, 1));

    // Convergence criteria must be positive.
    DOCTEST_CHECK_THROWS(model.setCanopyAirspaceConvergence(0.f, 10));
    DOCTEST_CHECK_THROWS(model.setCanopyAirspaceConvergence(-1.f, 10));
    DOCTEST_CHECK_THROWS(model.setCanopyAirspaceConvergence(0.01f, 0));
    DOCTEST_CHECK_NOTHROW(model.setCanopyAirspaceConvergence(0.01f, 10));
}

DOCTEST_TEST_CASE("EnergyBalanceModel Canopy Airspace Equilibrium") {
    // With the canopy in radiative equilibrium at the reference air temperature, there is no sensible or latent
    // source, so the airspace must recover the reference air temperature exactly.
    Context context;
    float Tref = 300.f;
    float canopy_height = 2.f;

    std::vector<uint> UUIDs = buildTestCanopy(context, 4, 3, canopy_height, 0.1f);

    // Longwave flux that exactly balances emission at Tref, and closed stomata so there is no latent flux.
    context.setPrimitiveData(UUIDs, "radiation_flux_LW", float(2.f * 5.67e-8 * pow(Tref, 4)));
    context.setPrimitiveData(UUIDs, "moisture_conductance", 0.f);
    context.setGlobalData("air_temperature_reference", Tref);
    context.setGlobalData("air_humidity_reference", 0.5f);
    context.setGlobalData("wind_speed_reference", 2.f);

    EnergyBalanceModel model(&context);
    model.disableMessages();
    model.addRadiationBand("LW");
    DOCTEST_CHECK_NOTHROW(model.enableCanopyAirspaceModel(UUIDs, {}, canopy_height, 4.f, 2.f, 1));
    DOCTEST_CHECK_NOTHROW(model.run());

    float T_canopy_air;
    DOCTEST_CHECK_NOTHROW(context.getGlobalData("canopy_air_temperature", T_canopy_air));
    DOCTEST_CHECK(T_canopy_air == doctest::Approx(Tref).epsilon(err_tol));

    // With no heat leaving the canopy, the surface layer must be neutral.
    float stability_parameter;
    DOCTEST_CHECK_NOTHROW(context.getGlobalData("canopy_stability_parameter", stability_parameter));
    DOCTEST_CHECK(std::fabs(stability_parameter) < 1e-3f);

    // Every primitive must have been given the airspace temperature.
    for (uint UUID: UUIDs) {
        float Ta;
        DOCTEST_CHECK_NOTHROW(context.getPrimitiveData(UUID, "air_temperature", Ta));
        DOCTEST_CHECK(Ta == doctest::Approx(Tref).epsilon(err_tol));
    }
}

DOCTEST_TEST_CASE("EnergyBalanceModel Canopy Airspace Heating and Cooling") {
    // A canopy heated well above the reference air temperature must warm the within-canopy air, and the
    // within-canopy air must remain between the reference air and the leaf temperature.
    Context context;
    float Tref = 300.f;
    float canopy_height = 2.f;

    std::vector<uint> UUIDs = buildTestCanopy(context, 4, 3, canopy_height, 0.1f);

    // Strong shortwave load with closed stomata forces the leaves well above air temperature.
    context.setPrimitiveData(UUIDs, "radiation_flux_SW", 600.f);
    // Incoming longwave that balances emission at Tref, so shortwave is a true net heat load.
    context.setPrimitiveData(UUIDs, "radiation_flux_LW", float(2.f * 5.67e-8 * pow(Tref, 4)));
    context.setPrimitiveData(UUIDs, "moisture_conductance", 0.f);
    context.setGlobalData("air_temperature_reference", Tref);
    context.setGlobalData("air_humidity_reference", 0.5f);
    context.setGlobalData("wind_speed_reference", 1.f);

    EnergyBalanceModel model(&context);
    model.disableMessages();
    model.addRadiationBand("SW");
    model.addRadiationBand("LW");
    DOCTEST_CHECK_NOTHROW(model.enableCanopyAirspaceModel(UUIDs, {}, canopy_height, 4.f, 3.f, 1));
    DOCTEST_CHECK_NOTHROW(model.run());

    float T_canopy_air;
    DOCTEST_CHECK_NOTHROW(context.getGlobalData("canopy_air_temperature", T_canopy_air));

    float T_leaf;
    DOCTEST_CHECK_NOTHROW(context.getPrimitiveData(UUIDs.at(0), "temperature", T_leaf));

    // The heated canopy must warm the air it sits in.
    DOCTEST_CHECK(T_canopy_air > Tref);
    // But the air cannot be warmer than the leaves that are heating it.
    DOCTEST_CHECK(T_canopy_air < T_leaf);
    // The effect must be substantial, not marginal, under this radiation load.
    DOCTEST_CHECK(T_canopy_air - Tref > 0.5f);
}

DOCTEST_TEST_CASE("EnergyBalanceModel Canopy Airspace Transpiration Feedback") {
    // A transpiring canopy must humidify and cool the within-canopy air relative to a non-transpiring one.
    // This is the feedback the model exists to represent.
    Context context;
    float Tref = 305.f;
    float canopy_height = 2.f;

    std::vector<uint> UUIDs = buildTestCanopy(context, 4, 3, canopy_height, 0.1f);
    context.setPrimitiveData(UUIDs, "radiation_flux_SW", 400.f);
    context.setPrimitiveData(UUIDs, "radiation_flux_LW", float(2.f * 5.67e-8 * pow(Tref, 4)));
    context.setGlobalData("air_temperature_reference", Tref);
    context.setGlobalData("air_humidity_reference", 0.4f);
    context.setGlobalData("wind_speed_reference", 1.f);

    // Case 1: closed stomata, no transpiration.
    context.setPrimitiveData(UUIDs, "moisture_conductance", 0.f);
    EnergyBalanceModel model_dry(&context);
    model_dry.disableMessages();
    model_dry.addRadiationBand("SW");
    model_dry.addRadiationBand("LW");
    DOCTEST_CHECK_NOTHROW(model_dry.enableCanopyAirspaceModel(UUIDs, {}, canopy_height, 4.f, 3.f, 1));
    DOCTEST_CHECK_NOTHROW(model_dry.run());

    float T_air_dry, humidity_dry;
    DOCTEST_CHECK_NOTHROW(context.getGlobalData("canopy_air_temperature", T_air_dry));
    DOCTEST_CHECK_NOTHROW(context.getGlobalData("canopy_air_humidity", humidity_dry));

    // Case 2: open stomata, active transpiration. Clear the warm-start so both cases begin identically.
    context.setGlobalData("canopy_air_temperature", Tref);
    context.setPrimitiveData(UUIDs, "moisture_conductance", 0.3f);
    EnergyBalanceModel model_wet(&context);
    model_wet.disableMessages();
    model_wet.addRadiationBand("SW");
    model_wet.addRadiationBand("LW");
    DOCTEST_CHECK_NOTHROW(model_wet.enableCanopyAirspaceModel(UUIDs, {}, canopy_height, 4.f, 3.f, 1));
    DOCTEST_CHECK_NOTHROW(model_wet.run());

    float T_air_wet, humidity_wet;
    DOCTEST_CHECK_NOTHROW(context.getGlobalData("canopy_air_temperature", T_air_wet));
    DOCTEST_CHECK_NOTHROW(context.getGlobalData("canopy_air_humidity", humidity_wet));

    // Transpiration must cool the within-canopy air relative to the non-transpiring case.
    DOCTEST_CHECK(T_air_wet < T_air_dry);
    // Transpiration must humidify the within-canopy air.
    DOCTEST_CHECK(humidity_wet > humidity_dry);
    // Humidity must remain physical.
    DOCTEST_CHECK(humidity_wet <= 1.f);
    DOCTEST_CHECK(humidity_wet > 0.f);
}

DOCTEST_TEST_CASE("EnergyBalanceModel Canopy Airspace Multilayer Gradient") {
    // A heated canopy ventilated from above must produce a vertical gradient in which the air is warmest at
    // the bottom, furthest from the fixed reference boundary condition at the canopy top.
    Context context;
    float Tref = 300.f;
    float canopy_height = 4.f;
    uint num_layers = 5;

    std::vector<uint> UUIDs = buildTestCanopy(context, 4, 10, canopy_height, 0.1f);
    context.setPrimitiveData(UUIDs, "radiation_flux_SW", 500.f);
    context.setPrimitiveData(UUIDs, "radiation_flux_LW", float(2.f * 5.67e-8 * pow(Tref, 4)));
    context.setPrimitiveData(UUIDs, "moisture_conductance", 0.f);
    context.setGlobalData("air_temperature_reference", Tref);
    context.setGlobalData("air_humidity_reference", 0.5f);
    context.setGlobalData("wind_speed_reference", 1.f);

    EnergyBalanceModel model(&context);
    model.disableMessages();
    model.addRadiationBand("SW");
    model.addRadiationBand("LW");
    DOCTEST_CHECK_NOTHROW(model.enableCanopyAirspaceModel(UUIDs, {}, canopy_height, 6.f, 3.f, num_layers));
    DOCTEST_CHECK_NOTHROW(model.run());

    std::vector<float> T_layers;
    DOCTEST_CHECK_NOTHROW(context.getGlobalData("canopy_air_temperature_layers", T_layers));
    DOCTEST_CHECK(T_layers.size() == num_layers);

    // Layer 0 is the bottom layer. Air temperature must decrease monotonically toward the canopy top, where
    // it is tied to the reference air.
    for (uint j = 0; j + 1 < num_layers; j++) {
        DOCTEST_CHECK(T_layers.at(j) > T_layers.at(j + 1));
    }
    // Every layer must be warmer than the reference air, since the canopy is a heat source throughout.
    for (uint j = 0; j < num_layers; j++) {
        DOCTEST_CHECK(T_layers.at(j) > Tref);
    }
    // The gradient must be resolvable, not numerical noise.
    DOCTEST_CHECK(T_layers.front() - T_layers.back() > 0.1f);
}

DOCTEST_TEST_CASE("EnergyBalanceModel Canopy Airspace Wind Profile") {
    // The Cionco profile must attenuate wind speed with depth into the canopy, and must reach the
    // canopy-top wind speed at the canopy top.
    Context context;
    float canopy_height = 4.f;
    float LAI = 3.f;

    // Two patches at known heights: one near the canopy top, one near the ground.
    uint UUID_top = context.addPatch(make_vec3(0, 0, 4.f), make_vec2(0.1f, 0.1f));
    uint UUID_bottom = context.addPatch(make_vec3(0, 0, 0.f), make_vec2(0.1f, 0.1f));
    std::vector<uint> UUIDs = {UUID_top, UUID_bottom};

    context.setPrimitiveData(UUIDs, "radiation_flux_SW", 100.f);
    context.setGlobalData("air_temperature_reference", 300.f);
    context.setGlobalData("air_humidity_reference", 0.5f);
    context.setGlobalData("wind_speed_reference", 3.f);

    EnergyBalanceModel model(&context);
    model.disableMessages();
    model.addRadiationBand("SW");
    DOCTEST_CHECK_NOTHROW(model.enableCanopyAirspaceModel(UUIDs, {}, canopy_height, 6.f, LAI, 1));
    DOCTEST_CHECK_NOTHROW(model.run());

    float U_top, U_bottom;
    DOCTEST_CHECK_NOTHROW(context.getPrimitiveData(UUID_top, "wind_speed", U_top));
    DOCTEST_CHECK_NOTHROW(context.getPrimitiveData(UUID_bottom, "wind_speed", U_bottom));

    // Wind must be attenuated with depth into the canopy.
    DOCTEST_CHECK(U_bottom < U_top);
    // The attenuation over the full canopy depth must follow exp(-a) with a = LAI/2.
    DOCTEST_CHECK(U_bottom / U_top == doctest::Approx(std::exp(-0.5f * LAI)).epsilon(0.01f));
    DOCTEST_CHECK(U_bottom > 0.f);
}

DOCTEST_TEST_CASE("EnergyBalanceModel Canopy Airspace Aerodynamic Resistance Scaling") {
    // At neutral stability, aerodynamic resistance is inversely proportional to wind speed, so doubling the reference
    // wind speed must halve the resistance, and a better-ventilated canopy must sit closer to the reference air.
    Context context;
    float Tref = 300.f;
    float canopy_height = 2.f;

    std::vector<uint> UUIDs = buildTestCanopy(context, 4, 3, canopy_height, 0.1f);
    context.setPrimitiveData(UUIDs, "radiation_flux_SW", 500.f);
    context.setPrimitiveData(UUIDs, "radiation_flux_LW", float(2.f * 5.67e-8 * pow(Tref, 4)));
    context.setPrimitiveData(UUIDs, "moisture_conductance", 0.f);
    context.setGlobalData("air_temperature_reference", Tref);
    context.setGlobalData("air_humidity_reference", 0.5f);

    EnergyBalanceModel model(&context);
    model.disableMessages();
    model.addRadiationBand("SW");
    model.addRadiationBand("LW");
    DOCTEST_CHECK_NOTHROW(model.enableCanopyAirspaceModel(UUIDs, {}, canopy_height, 4.f, 2.f, 1));
    model.disableCanopyAirspaceStabilityCorrection();

    context.setGlobalData("wind_speed_reference", 1.f);
    DOCTEST_CHECK_NOTHROW(model.run());
    float ra_slow, T_air_slow;
    DOCTEST_CHECK_NOTHROW(context.getGlobalData("aerodynamic_resistance", ra_slow));
    DOCTEST_CHECK_NOTHROW(context.getGlobalData("canopy_air_temperature", T_air_slow));

    context.setGlobalData("wind_speed_reference", 2.f);
    DOCTEST_CHECK_NOTHROW(model.run());
    float ra_fast, T_air_fast;
    DOCTEST_CHECK_NOTHROW(context.getGlobalData("aerodynamic_resistance", ra_fast));
    DOCTEST_CHECK_NOTHROW(context.getGlobalData("canopy_air_temperature", T_air_fast));

    // Doubling wind speed must halve the aerodynamic resistance.
    DOCTEST_CHECK(ra_fast == doctest::Approx(0.5f * ra_slow).epsilon(err_tol));
    DOCTEST_CHECK(ra_slow > 0.f);
    // Better ventilation must bring the within-canopy air closer to the reference air.
    DOCTEST_CHECK(T_air_fast - Tref < T_air_slow - Tref);
}

// Solve a single-layer canopy airspace over a 2 m canopy with a 4 m reference height and LAI of 2, under a given net
// radiation load and with closed stomata, and return the stability diagnostics.
static void runStabilityCase(float shortwave_W_m2, float longwave_temperature_K, float wind_speed, bool stability_correction, float &aerodynamic_resistance, float &friction_velocity, float &stability_parameter, float &T_canopy_air) {
    Context context;
    float Tref = 300.f;
    std::vector<uint> UUIDs = buildTestCanopy(context, 4, 3, 2.f, 0.1f);
    context.setPrimitiveData(UUIDs, "radiation_flux_SW", shortwave_W_m2);
    context.setPrimitiveData(UUIDs, "radiation_flux_LW", float(2.f * 5.67e-8 * pow(longwave_temperature_K, 4)));
    context.setPrimitiveData(UUIDs, "moisture_conductance", 0.f);
    context.setGlobalData("air_temperature_reference", Tref);
    context.setGlobalData("air_humidity_reference", 0.5f);
    context.setGlobalData("wind_speed_reference", wind_speed);

    EnergyBalanceModel model(&context);
    model.disableMessages();
    model.addRadiationBand("SW");
    model.addRadiationBand("LW");
    model.enableCanopyAirspaceModel(UUIDs, {}, 2.f, 4.f, 2.f, 1);
    if (stability_correction) {
        model.enableCanopyAirspaceStabilityCorrection();
    } else {
        model.disableCanopyAirspaceStabilityCorrection();
    }
    model.run();

    context.getGlobalData("aerodynamic_resistance", aerodynamic_resistance);
    context.getGlobalData("friction_velocity", friction_velocity);
    context.getGlobalData("canopy_stability_parameter", stability_parameter);
    context.getGlobalData("canopy_air_temperature", T_canopy_air);
}

DOCTEST_TEST_CASE("EnergyBalanceModel Canopy Airspace Stability Correction Direction") {
    // A canopy heated above the reference air makes the surface layer unstable, which enhances turbulent exchange, so
    // the aerodynamic resistance must fall below its neutral value. A canopy cooled below the reference air by
    // longwave loss at night makes it stable, which suppresses exchange, so the resistance must rise above neutral.
    float Tref = 300.f;

    float ra_neutral, ustar_neutral, zeta_neutral, T_neutral;
    float ra_unstable, ustar_unstable, zeta_unstable, T_unstable;
    DOCTEST_CHECK_NOTHROW(runStabilityCase(600.f, Tref, 1.f, false, ra_neutral, ustar_neutral, zeta_neutral, T_neutral));
    DOCTEST_CHECK_NOTHROW(runStabilityCase(600.f, Tref, 1.f, true, ra_unstable, ustar_unstable, zeta_unstable, T_unstable));

    DOCTEST_CHECK(zeta_neutral == 0.f);
    DOCTEST_CHECK(zeta_unstable < -0.1f);
    DOCTEST_CHECK(ra_unstable < 0.9f * ra_neutral);
    DOCTEST_CHECK(ustar_unstable > ustar_neutral);
    // Stronger mixing must hold the heated canopy air closer to the reference air.
    DOCTEST_CHECK(T_unstable > Tref);
    DOCTEST_CHECK(T_unstable < T_neutral);

    float ra_neutral_night, ustar_neutral_night, zeta_neutral_night, T_neutral_night;
    float ra_stable, ustar_stable, zeta_stable, T_stable;
    DOCTEST_CHECK_NOTHROW(runStabilityCase(0.f, Tref - 10.f, 2.f, false, ra_neutral_night, ustar_neutral_night, zeta_neutral_night, T_neutral_night));
    DOCTEST_CHECK_NOTHROW(runStabilityCase(0.f, Tref - 10.f, 2.f, true, ra_stable, ustar_stable, zeta_stable, T_stable));

    DOCTEST_CHECK(zeta_stable > 0.01f);
    DOCTEST_CHECK(ra_stable > 1.05f * ra_neutral_night);
    DOCTEST_CHECK(ustar_stable < ustar_neutral_night);
    // Weaker mixing must let the cooling canopy air depart further from the reference air.
    DOCTEST_CHECK(T_stable < T_neutral_night);
}

DOCTEST_TEST_CASE("EnergyBalanceModel Canopy Airspace Stability Correction Consistency") {
    // The converged stability must satisfy Monin-Obukhov similarity theory: the reported friction velocity and
    // aerodynamic resistance must follow from the reported stability parameter through the published stability
    // functions, and the stability parameter must in turn be the one implied by the sensible heat flux leaving the
    // canopy. Both the unstable and stable branches of the stability functions are checked.
    const float k = 0.41f;
    const float Tref = 300.f;
    const float h = 2.f, zr = 4.f, LAI = 2.f;
    const float exp_half_LAI = std::exp(-0.5f * LAI);
    const float z0 = h * exp_half_LAI * (1.f - exp_half_LAI);
    const float d = h * (1.f - 2.f / LAI * (1.f - exp_half_LAI));
    const float rho = 101000.f / (8.314462618f * Tref);
    const float cp = 29.25f;

    // Paulson (1970) for unstable and Beljaars and Holtslag (1991) for stable conditions.
    auto psi_m = [](float zeta) {
        if (zeta < 0.f) {
            float x = std::pow(1.f - 16.f * zeta, 0.25f);
            return 2.f * std::log((1.f + x) / 2.f) + std::log((1.f + x * x) / 2.f) - 2.f * std::atan(x) + 0.5f * float(M_PI);
        }
        return -zeta - (2.f / 3.f) * (zeta - 5.f / 0.35f) * std::exp(-0.35f * zeta) - (2.f / 3.f) * 5.f / 0.35f;
    };
    auto psi_h = [](float zeta) {
        if (zeta < 0.f) {
            return 2.f * std::log((1.f + std::sqrt(1.f - 16.f * zeta)) / 2.f);
        }
        return -std::pow(1.f + 2.f * zeta / 3.f, 1.5f) - (2.f / 3.f) * (zeta - 5.f / 0.35f) * std::exp(-0.35f * zeta) - (2.f / 3.f) * 5.f / 0.35f + 1.f;
    };

    struct StabilityCase {
        float shortwave;
        float longwave_temperature;
        float wind_speed;
    };
    for (const StabilityCase &c: {StabilityCase{600.f, Tref, 1.f}, StabilityCase{0.f, Tref - 10.f, 2.f}}) {
        float ra, ustar, zeta, T_air;
        DOCTEST_CHECK_NOTHROW(runStabilityCase(c.shortwave, c.longwave_temperature, c.wind_speed, true, ra, ustar, zeta, T_air));
        float inverse_L = zeta / (zr - d);

        float ustar_expected = k * c.wind_speed / (std::log((zr - d) / z0) - psi_m(zeta) + psi_m(z0 * inverse_L));
        DOCTEST_CHECK(ustar == doctest::Approx(ustar_expected).epsilon(err_tol));

        float ra_expected = (std::log((zr - d) / (h - d)) - psi_h(zeta) + psi_h((h - d) * inverse_L)) / (k * ustar_expected);
        DOCTEST_CHECK(ra == doctest::Approx(ra_expected).epsilon(err_tol));

        // Stability parameter implied by the sensible heat flux from the canopy air to the reference air (there is no
        // water vapor flux, since the stomata are closed). The iteration stops once the stability settles within a
        // tolerance, so agreement is checked to within a few percent.
        float sensible_flux = cp * rho / ra * (T_air - Tref);
        float zeta_expected = -(zr - d) * k * 9.81f * sensible_flux / (rho * cp * Tref * std::pow(ustar, 3));
        DOCTEST_CHECK(zeta == doctest::Approx(zeta_expected).epsilon(0.03));
    }
}

DOCTEST_TEST_CASE("EnergyBalanceModel Canopy Airspace Soil Node") {
    // The soil exchanges heat with the lowest canopy layer, and its own surface energy balance must be driven by
    // that layer's air rather than by the air above the canopy. A strongly heated soil must therefore warm the
    // bottom of the airspace, and the soil surface must equilibrate with the canopy air rather than the reference.
    Context context;
    float Tref = 300.f;
    float canopy_height = 2.f;

    std::vector<uint> UUIDs = buildTestCanopy(context, 4, 4, canopy_height, 0.1f);
    context.setPrimitiveData(UUIDs, "radiation_flux_SW", 200.f);
    context.setPrimitiveData(UUIDs, "radiation_flux_LW", float(2.f * 5.67e-8 * pow(Tref, 4)));
    context.setPrimitiveData(UUIDs, "moisture_conductance", 0.f);
    context.setGlobalData("air_temperature_reference", Tref);
    context.setGlobalData("air_humidity_reference", 0.5f);
    context.setGlobalData("wind_speed_reference", 1.f);

    // Run without a soil node.
    EnergyBalanceModel model_nosoil(&context);
    model_nosoil.disableMessages();
    model_nosoil.addRadiationBand("SW");
    model_nosoil.addRadiationBand("LW");
    DOCTEST_CHECK_NOTHROW(model_nosoil.enableCanopyAirspaceModel(UUIDs, {}, canopy_height, 4.f, 2.f, 3));
    DOCTEST_CHECK_NOTHROW(model_nosoil.run(UUIDs));
    std::vector<float> T_layers_nosoil;
    DOCTEST_CHECK_NOTHROW(context.getGlobalData("canopy_air_temperature_layers", T_layers_nosoil));

    // Add a strongly heated ground surface and run with a soil node. The ground absorbs a large radiation load, so
    // it acts as a heat source into the bottom of the canopy airspace.
    uint UUID_ground = context.addPatch(make_vec3(0, 0, 0), make_vec2(1.f, 1.f));
    context.setPrimitiveData(UUID_ground, "radiation_flux_SW", 800.f);
    context.setPrimitiveData(UUID_ground, "radiation_flux_LW", float(2.f * 5.67e-8 * pow(Tref, 4)));
    context.setPrimitiveData(UUID_ground, "twosided_flag", uint(0));
    context.setGlobalData("canopy_air_temperature_layers", std::vector<float>{});

    std::vector<uint> UUIDs_with_ground = UUIDs;
    UUIDs_with_ground.push_back(UUID_ground);

    EnergyBalanceModel model_soil(&context);
    model_soil.disableMessages();
    model_soil.addRadiationBand("SW");
    model_soil.addRadiationBand("LW");
    DOCTEST_CHECK_NOTHROW(model_soil.enableCanopyAirspaceModel(UUIDs, {UUID_ground}, canopy_height, 4.f, 2.f, 3));
    DOCTEST_CHECK_NOTHROW(model_soil.run(UUIDs_with_ground));
    std::vector<float> T_layers_soil;
    DOCTEST_CHECK_NOTHROW(context.getGlobalData("canopy_air_temperature_layers", T_layers_soil));

    // The heated soil must warm the bottom layer.
    DOCTEST_CHECK(T_layers_soil.at(0) > T_layers_nosoil.at(0));
    DOCTEST_CHECK(T_layers_soil.at(0) - T_layers_nosoil.at(0) > 0.5f);

    // The soil must have been driven by the bottom layer's air, not by the reference air. Its air temperature
    // primitive data must equal the bottom layer value that the model solved.
    float T_air_ground;
    DOCTEST_CHECK_NOTHROW(context.getPrimitiveData(UUID_ground, "air_temperature", T_air_ground));
    DOCTEST_CHECK(T_air_ground == doctest::Approx(T_layers_soil.at(0)).epsilon(err_tol));
    DOCTEST_CHECK(T_air_ground != doctest::Approx(Tref).epsilon(err_tol));

    // The ground must also receive the within-canopy wind speed, which is attenuated well below the reference.
    float U_ground;
    DOCTEST_CHECK_NOTHROW(context.getPrimitiveData(UUID_ground, "wind_speed", U_ground));
    DOCTEST_CHECK(U_ground > 0.f);
    DOCTEST_CHECK(U_ground < 1.f);
}

// Result of a single-layer canopy airspace solution over a soil surface, reduced to fluxes per unit ground area so that
// the energy and water leaving the surfaces can be compared with what the network transports to the reference height.
struct SoilCouplingResult {
    float canopy_air_temperature_K;
    float soil_temperature_K;
    float soil_wind_speed_m_s;
    float soil_conductance_out;
    float soil_conductance_in;
    float surface_sensible_flux_W_m2;    // leaves plus soil, as computed by the surface energy balance
    float surface_latent_flux_W_m2;      // leaves plus soil, as computed by the surface energy balance
    float atmospheric_sensible_flux_W_m2; // transported from the canopy air to the reference height
    float atmospheric_latent_flux_W_m2;   // transported from the canopy air to the reference height
};

// Builds a 1.2 m2 canopy (LAI 2, so 0.6 m2 of ground) over a square soil surface of side ground_extent_factor times the
// canopy footprint, tiled into ground_subdivisions x ground_subdivisions patches, and solves the canopy airspace model.
static SoilCouplingResult runSoilCouplingScene(uint ground_subdivisions, float ground_extent_factor, float soil_moisture_conductance, float soil_boundarylayer_conductance) {
    Context context;
    const float Tref = 300.f;
    const float RHref = 0.4f;
    const float canopy_height = 2.f;
    const float LAI = 2.f;

    std::vector<uint> leaves = buildTestCanopy(context, 40, 3, canopy_height, 0.1f);
    const float ground_area = context.sumPrimitiveSurfaceArea(leaves) / LAI;
    const float ground_side = ground_extent_factor * std::sqrt(ground_area);
    const float tile_side = ground_side / float(ground_subdivisions);

    std::vector<uint> ground;
    for (uint i = 0; i < ground_subdivisions; i++) {
        for (uint j = 0; j < ground_subdivisions; j++) {
            ground.push_back(context.addPatch(make_vec3(tile_side * (float(i) + 0.5f), tile_side * (float(j) + 0.5f), 0), make_vec2(tile_side, tile_side)));
        }
    }

    context.setPrimitiveData(leaves, "radiation_flux_SW", 300.f);
    context.setPrimitiveData(leaves, "radiation_flux_LW", float(2.f * 5.67e-8 * pow(Tref, 4)));
    context.setPrimitiveData(leaves, "moisture_conductance", 0.2f);
    context.setPrimitiveData(ground, "radiation_flux_SW", 400.f);
    context.setPrimitiveData(ground, "radiation_flux_LW", float(5.67e-8 * pow(Tref, 4)));
    context.setPrimitiveData(ground, "twosided_flag", uint(0));
    context.setPrimitiveData(ground, "moisture_conductance", soil_moisture_conductance);
    if (soil_boundarylayer_conductance > 0.f) {
        context.setPrimitiveData(ground, "boundarylayer_conductance", soil_boundarylayer_conductance);
    }
    context.setGlobalData("air_temperature_reference", Tref);
    context.setGlobalData("air_humidity_reference", RHref);
    context.setGlobalData("wind_speed_reference", 2.f);

    std::vector<uint> all_UUIDs = leaves;
    all_UUIDs.insert(all_UUIDs.end(), ground.begin(), ground.end());

    EnergyBalanceModel model(&context);
    model.disableMessages();
    model.addRadiationBand("SW");
    model.addRadiationBand("LW");
    model.enableCanopyAirspaceModel(leaves, ground, canopy_height, 4.f, LAI, 1);
    model.setCanopyAirspaceConvergence(1e-4f, 500);
    model.run(all_UUIDs);

    SoilCouplingResult result{};
    float canopy_air_humidity;
    float aerodynamic_resistance;
    context.getGlobalData("canopy_air_temperature", result.canopy_air_temperature_K);
    context.getGlobalData("canopy_air_humidity", canopy_air_humidity);
    context.getGlobalData("aerodynamic_resistance", aerodynamic_resistance);

    // The canopy air exchanges with the reference air through the aerodynamic conductance.
    const float Patm = 101000.f;
    const float g_a = Patm / (R * Tref) / aerodynamic_resistance;
    const float x_canopy_air = canopy_air_humidity * esat_Pa(result.canopy_air_temperature_K) / Patm;
    const float x_reference = RHref * esat_Pa(Tref) / Patm;
    result.atmospheric_sensible_flux_W_m2 = cp_air_mol * g_a * (result.canopy_air_temperature_K - Tref);
    result.atmospheric_latent_flux_W_m2 = lambda_mol * g_a * (x_canopy_air - x_reference);

    // Leaf fluxes are converted to a ground-area basis through the leaf area index; soil fluxes are area-averaged over
    // the soil, since the soil surface underlies the whole canopy footprint.
    const float soil_area = context.sumPrimitiveSurfaceArea(ground);
    float leaf_H, leaf_LE, soil_H, soil_LE, soil_T;
    context.calculatePrimitiveDataAreaWeightedSum(leaves, "sensible_flux", leaf_H);
    context.calculatePrimitiveDataAreaWeightedSum(leaves, "latent_flux", leaf_LE);
    context.calculatePrimitiveDataAreaWeightedSum(ground, "sensible_flux", soil_H);
    context.calculatePrimitiveDataAreaWeightedSum(ground, "latent_flux", soil_LE);
    context.calculatePrimitiveDataAreaWeightedSum(ground, "temperature", soil_T);
    result.surface_sensible_flux_W_m2 = leaf_H / ground_area + soil_H / soil_area;
    result.surface_latent_flux_W_m2 = leaf_LE / ground_area + soil_LE / soil_area;
    result.soil_temperature_K = soil_T / soil_area;

    context.getPrimitiveData(ground.front(), "wind_speed", result.soil_wind_speed_m_s);
    context.getPrimitiveData(ground.front(), "boundarylayer_conductance_out", result.soil_conductance_out);
    result.soil_conductance_in = -1.f;
    if (context.doesPrimitiveDataExist(ground.front(), "boundarylayer_conductance")) {
        context.getPrimitiveData(ground.front(), "boundarylayer_conductance", result.soil_conductance_in);
    }
    return result;
}

DOCTEST_TEST_CASE("EnergyBalanceModel Canopy Airspace Soil Exchange Conserves Energy") {
    // The heat and water vapor the soil surface energy balance releases must be exactly what the airspace network
    // receives, so that everything leaving the surfaces is carried to the reference height. A single large ground tile
    // over an evaporating soil exercises both the soil conductance and the soil moisture pathway.
    SoilCouplingResult result = runSoilCouplingScene(1, 1.f, 0.2f, 0.f);

    DOCTEST_CHECK(result.surface_latent_flux_W_m2 > 100.f);
    DOCTEST_CHECK(std::fabs(result.surface_sensible_flux_W_m2 - result.atmospheric_sensible_flux_W_m2) < 1.f);
    DOCTEST_CHECK(std::fabs(result.surface_latent_flux_W_m2 - result.atmospheric_latent_flux_W_m2) < 1.f);
}

DOCTEST_TEST_CASE("EnergyBalanceModel Canopy Airspace Soil Independent Of Ground Tiling") {
    // Subdividing the ground into more primitives of the same total area describes the same soil surface, so it must
    // not change the soil temperature or the canopy air temperature.
    SoilCouplingResult coarse = runSoilCouplingScene(1, 1.f, 0.f, 0.f);
    SoilCouplingResult fine = runSoilCouplingScene(10, 1.f, 0.f, 0.f);

    DOCTEST_CHECK(std::fabs(coarse.soil_temperature_K - fine.soil_temperature_K) < 0.05f);
    DOCTEST_CHECK(std::fabs(coarse.canopy_air_temperature_K - fine.canopy_air_temperature_K) < 0.01f);
}

DOCTEST_TEST_CASE("EnergyBalanceModel Canopy Airspace Soil Uses Kustas-Norman Conductance By Default") {
    // Without a user-supplied value, ground primitives of the airspace model use the bare-soil conductance of Kustas and
    // Norman (1999) at the within-canopy wind speed near the soil, the same expression as the "Ground" model of the
    // boundary-layer conductance plug-in.
    SoilCouplingResult result = runSoilCouplingScene(1, 1.f, 0.f, 0.f);

    float expected_conductance = (0.004f + 0.012f * result.soil_wind_speed_m_s) * 41.56f;
    DOCTEST_CHECK(result.soil_wind_speed_m_s > 0.f);
    DOCTEST_CHECK(result.soil_conductance_out == doctest::Approx(expected_conductance).epsilon(1e-5));
    // The default must not be written into the user-facing input data.
    DOCTEST_CHECK(result.soil_conductance_in == -1.f);
}

DOCTEST_TEST_CASE("EnergyBalanceModel Canopy Airspace Soil Respects User Conductance") {
    // A boundary-layer conductance set on the ground primitives (e.g., by the boundary-layer conductance plug-in) must be
    // used unchanged, and the airspace network must exchange heat with the soil through that same conductance.
    const float user_conductance = 1.f;
    SoilCouplingResult result = runSoilCouplingScene(1, 1.f, 0.2f, user_conductance);

    DOCTEST_CHECK(result.soil_conductance_in == user_conductance);
    DOCTEST_CHECK(result.soil_conductance_out == user_conductance);
    DOCTEST_CHECK(std::fabs(result.surface_sensible_flux_W_m2 - result.atmospheric_sensible_flux_W_m2) < 1.f);
    DOCTEST_CHECK(std::fabs(result.surface_latent_flux_W_m2 - result.atmospheric_latent_flux_W_m2) < 1.f);
}

DOCTEST_TEST_CASE("EnergyBalanceModel Canopy Airspace Soil Exchange Is Per Unit Ground Area") {
    // The soil underlies the whole canopy footprint, so a uniform ground surface extending beyond the footprint must
    // supply the same flux density to the canopy air as one that matches it, not a flux scaled by its excess area.
    SoilCouplingResult matched = runSoilCouplingScene(2, 1.f, 0.2f, 0.f);
    SoilCouplingResult oversized = runSoilCouplingScene(4, 2.f, 0.2f, 0.f);

    DOCTEST_CHECK(std::fabs(matched.canopy_air_temperature_K - oversized.canopy_air_temperature_K) < 0.01f);
    DOCTEST_CHECK(std::fabs(matched.soil_temperature_K - oversized.soil_temperature_K) < 0.05f);
}

DOCTEST_TEST_CASE("EnergyBalanceModel Surface Energy Balance Closes With Reported Fluxes") {
    // The solved surface temperature must zero the energy balance formed from the fluxes written to the Context, so the
    // latent heat flux used inside the solver must be the same one reported afterward.
    Context context;
    uint UUID = context.addPatch(make_vec3(0, 0, 1), make_vec2(0.1f, 0.1f));
    context.setPrimitiveData(UUID, "radiation_flux_SW", 600.f);
    context.setPrimitiveData(UUID, "radiation_flux_LW", float(2.f * 5.67e-8 * pow(300.f, 4)));
    context.setPrimitiveData(UUID, "air_temperature", 303.f);
    context.setPrimitiveData(UUID, "air_humidity", 0.3f);
    context.setPrimitiveData(UUID, "wind_speed", 1.f);
    context.setPrimitiveData(UUID, "moisture_conductance", 0.5f);

    EnergyBalanceModel model(&context);
    model.disableMessages();
    model.addRadiationBand("SW");
    model.addRadiationBand("LW");
    model.optionalOutputPrimitiveData("net_radiation_flux");
    DOCTEST_CHECK_NOTHROW(model.run(std::vector<uint>{UUID}));

    float net_radiation, sensible, latent;
    context.getPrimitiveData(UUID, "net_radiation_flux", net_radiation);
    context.getPrimitiveData(UUID, "sensible_flux", sensible);
    context.getPrimitiveData(UUID, "latent_flux", latent);

    DOCTEST_CHECK(latent > 100.f);
    DOCTEST_CHECK(std::fabs(net_radiation - sensible - latent) < 0.5f);
}

//! A Context holding separate leaves of 5 x 4 cm, each made of several primitives, and the same leaves as a file loader leaves them: all in one mesh object
struct LeavesAsMesh {
    Context context;
    std::vector<uint> leaf_UUIDs;
    Context context_mesh;
    std::vector<uint> mesh_UUIDs;

    LeavesAsMesh() {
        for (int leaf = 0; leaf < 40; leaf++) {
            const uint objID = context.addTileObject(make_vec3(0.1f * float(leaf % 8), 0.1f * float(leaf / 8), 1.f + 0.01f * float(leaf)), make_vec2(0.05f, 0.04f), make_SphericalCoord(0.3f + 0.02f * float(leaf), 0.4f * float(leaf)), make_int2(2, 2));
            const std::vector<uint> UUIDs = context.getObjectPrimitiveUUIDs(objID);
            leaf_UUIDs.insert(leaf_UUIDs.end(), UUIDs.begin(), UUIDs.end());
        }
        const std::string filename = (std::filesystem::temp_directory_path() / "helios_test_energybalance_mesh.obj").string();
        context.writeOBJ(filename, leaf_UUIDs, true);
        mesh_UUIDs = context_mesh.loadOBJ(filename.c_str(), true);
        std::filesystem::remove(filename);
    }
};

DOCTEST_TEST_CASE("EnergyBalanceModel gives leaves loaded from a file as one mesh the temperature of separate leaves") {
    // A file loader puts everything it reads in one mesh object, and the default length scale of the boundary layer was the square root of the area of that object: the area of the whole plant instead of
    // that of a leaf, which made the leaves several degrees too hot
    LeavesAsMesh leaves;
    DOCTEST_REQUIRE(leaves.context_mesh.getUniquePrimitiveParentObjectIDs(leaves.mesh_UUIDs).size() == 1);

    std::vector<float> mean_conductance, mean_temperature;
    for (int as_mesh = 0; as_mesh < 2; as_mesh++) {
        Context &context = as_mesh ? leaves.context_mesh : leaves.context;
        const std::vector<uint> &UUIDs = as_mesh ? leaves.mesh_UUIDs : leaves.leaf_UUIDs;
        context.setPrimitiveData(UUIDs, "radiation_flux_LW", float(2.f * 5.67e-8 * pow(300, 4)));
        context.setPrimitiveData(UUIDs, "radiation_flux_SW", 400.f);
        context.setPrimitiveData(UUIDs, "air_temperature", 300.f);
        context.setPrimitiveData(UUIDs, "air_humidity", 0.5f);
        context.setPrimitiveData(UUIDs, "wind_speed", 1.f);
        EnergyBalanceModel energybalance(&context);
        energybalance.disableMessages();
        energybalance.addRadiationBand({"LW", "SW"});
        energybalance.optionalOutputPrimitiveData("boundarylayer_conductance_out");
        energybalance.run(UUIDs);
        float mean = 0.f;
        context.calculatePrimitiveDataAreaWeightedMean(UUIDs, "boundarylayer_conductance_out", mean);
        mean_conductance.push_back(mean);
        context.calculatePrimitiveDataAreaWeightedMean(UUIDs, "temperature", mean);
        mean_temperature.push_back(mean);
    }
    DOCTEST_CHECK(mean_conductance.at(0) == doctest::Approx(0.135f * 2.f * std::sqrt(1.f / std::sqrt(0.05f * 0.04f))).epsilon(0.01).scale(0));
    DOCTEST_CHECK(mean_conductance.at(1) == doctest::Approx(mean_conductance.at(0)).epsilon(0.01).scale(0));
    DOCTEST_CHECK(std::fabs(mean_temperature.at(1) - mean_temperature.at(0)) < 0.05f);
}

DOCTEST_TEST_CASE("EnergyBalanceModel Canopy Airspace Requires Primitives In Run Set") {
    // Every primitive exchanging with the airspace must also have its surface energy balance solved, otherwise it
    // would be driven by an air state that nothing recomputes.
    Context context;
    float Tref = 300.f;
    std::vector<uint> UUIDs = buildTestCanopy(context, 4, 3, 2.f, 0.1f);
    context.setPrimitiveData(UUIDs, "radiation_flux_SW", 200.f);
    context.setPrimitiveData(UUIDs, "radiation_flux_LW", float(2.f * 5.67e-8 * pow(Tref, 4)));
    context.setGlobalData("air_temperature_reference", Tref);
    context.setGlobalData("air_humidity_reference", 0.5f);
    context.setGlobalData("wind_speed_reference", 1.f);

    uint UUID_ground = context.addPatch(make_vec3(0, 0, 0), make_vec2(1.f, 1.f));
    context.setPrimitiveData(UUID_ground, "radiation_flux_SW", 200.f);
    context.setPrimitiveData(UUID_ground, "radiation_flux_LW", float(2.f * 5.67e-8 * pow(Tref, 4)));
    context.setPrimitiveData(UUID_ground, "temperature", 310.f);

    EnergyBalanceModel model(&context);
    model.disableMessages();
    model.addRadiationBand("SW");
    model.addRadiationBand("LW");
    DOCTEST_CHECK_NOTHROW(model.enableCanopyAirspaceModel(UUIDs, {UUID_ground}, 2.f, 4.f, 3.f, 2));

    // Ground is part of the airspace but excluded from the primitives being solved.
    DOCTEST_CHECK_THROWS(model.run(UUIDs));

    // Including it must work.
    std::vector<uint> UUIDs_all = UUIDs;
    UUIDs_all.push_back(UUID_ground);
    DOCTEST_CHECK_NOTHROW(model.run(UUIDs_all));

    // Listing a primitive twice is rejected in canopy airspace mode as well.
    UUIDs_all.push_back(UUID_ground);
    DOCTEST_CHECK_THROWS_WITH_AS(model.run(UUIDs_all), doctest::Contains("appears more than once"), std::runtime_error);
}

DOCTEST_TEST_CASE("EnergyBalanceModel Canopy Airspace Dynamic Mode Rejected") {
    // The airspace model solves a steady state and must refuse the dynamic form of run() rather than
    // silently ignoring the timestep.
    Context context;
    std::vector<uint> UUIDs = buildTestCanopy(context, 2, 2, 2.f, 0.1f);
    context.setPrimitiveData(UUIDs, "radiation_flux_SW", 100.f);
    context.setGlobalData("air_temperature_reference", 300.f);
    context.setGlobalData("wind_speed_reference", 1.f);

    EnergyBalanceModel model(&context);
    model.disableMessages();
    model.addRadiationBand("SW");
    DOCTEST_CHECK_NOTHROW(model.enableCanopyAirspaceModel(UUIDs, {}, 2.f, 4.f, 2.f, 1));

    DOCTEST_CHECK_THROWS(model.run(10.f));

    // After disabling, the dynamic form must work again.
    DOCTEST_CHECK_NOTHROW(model.disableCanopyAirspaceModel());
    DOCTEST_CHECK_NOTHROW(model.run(10.f));
}

DOCTEST_TEST_CASE("EnergyBalanceModel Canopy Airspace Zero Wind Rejected") {
    // Aerodynamic resistance is inversely proportional to wind speed, so a zero reference wind speed must
    // produce a clear error rather than a division by zero.
    Context context;
    std::vector<uint> UUIDs = buildTestCanopy(context, 2, 2, 2.f, 0.1f);
    context.setPrimitiveData(UUIDs, "radiation_flux_SW", 100.f);
    context.setGlobalData("air_temperature_reference", 300.f);
    context.setGlobalData("wind_speed_reference", 0.f);

    EnergyBalanceModel model(&context);
    model.disableMessages();
    model.addRadiationBand("SW");
    model.addRadiationBand("LW");
    DOCTEST_CHECK_NOTHROW(model.enableCanopyAirspaceModel(UUIDs, {}, 2.f, 4.f, 2.f, 1));
    DOCTEST_CHECK_THROWS(model.run());
}

DOCTEST_TEST_CASE("EnergyBalanceModel Canopy Airspace Empty Layer Regression") {
    // Requesting more layers than there are canopy primitives, or a strongly non-uniform distribution of leaf
    // area, must not silently produce layers containing no leaf area. Such a layer contributes no source term
    // and the solver would interpolate a temperature through it without any indication to the user.
    Context context;
    float Tref = 300.f;
    float canopy_height = 2.f;

    // Four primitives but ten requested layers: at most one layer can be started per primitive.
    std::vector<uint> UUIDs = buildTestCanopy(context, 1, 4, canopy_height, 0.1f);
    context.setPrimitiveData(UUIDs, "radiation_flux_SW", 400.f);
    context.setPrimitiveData(UUIDs, "radiation_flux_LW", float(2.f * 5.67e-8 * pow(Tref, 4)));
    context.setPrimitiveData(UUIDs, "moisture_conductance", 0.f);
    context.setGlobalData("air_temperature_reference", Tref);
    context.setGlobalData("air_humidity_reference", 0.5f);
    context.setGlobalData("wind_speed_reference", 1.f);

    EnergyBalanceModel model(&context);
    model.disableMessages();
    model.addRadiationBand("SW");
    model.addRadiationBand("LW");

    // Ten layers cannot be filled by four primitives. Layer assignment happens when the model is run, so the
    // error surfaces there rather than at configuration time.
    DOCTEST_CHECK_NOTHROW(model.enableCanopyAirspaceModel(UUIDs, {}, canopy_height, 4.f, 3.f, 10));
    DOCTEST_CHECK_THROWS(model.run());

    // A layer count the geometry can support must still work.
    EnergyBalanceModel model_ok(&context);
    model_ok.disableMessages();
    model_ok.addRadiationBand("SW");
    model_ok.addRadiationBand("LW");
    DOCTEST_CHECK_NOTHROW(model_ok.enableCanopyAirspaceModel(UUIDs, {}, canopy_height, 4.f, 3.f, 2));
    DOCTEST_CHECK_NOTHROW(model_ok.run());
}

DOCTEST_TEST_CASE("EnergyBalanceModel Canopy Airspace Forces Conductance Output") {
    // The airspace solution weights leaves by their boundary-layer conductance, so enabling the model must add
    // 'boundarylayer_conductance_out' to the outputs. Boundary-layer conductance is set explicitly here so that
    // the separate path which enables this output when the conductance is calculated internally does not fire.
    Context context;
    float Tref = 300.f;
    float canopy_height = 2.f;

    std::vector<uint> UUIDs = buildTestCanopy(context, 4, 3, canopy_height, 0.1f);
    context.setPrimitiveData(UUIDs, "radiation_flux_SW", 300.f);
    context.setPrimitiveData(UUIDs, "radiation_flux_LW", float(2.f * 5.67e-8 * pow(Tref, 4)));
    context.setPrimitiveData(UUIDs, "boundarylayer_conductance", 1.5f);
    context.setPrimitiveData(UUIDs, "moisture_conductance", 0.2f);
    context.setGlobalData("air_temperature_reference", Tref);
    context.setGlobalData("air_humidity_reference", 0.5f);
    context.setGlobalData("wind_speed_reference", 1.f);

    EnergyBalanceModel model(&context);
    model.disableMessages();
    model.addRadiationBand("SW");
    model.addRadiationBand("LW");
    DOCTEST_CHECK_NOTHROW(model.enableCanopyAirspaceModel(UUIDs, {}, canopy_height, 4.f, 3.f, 1));
    DOCTEST_CHECK_NOTHROW(model.run());

    for (uint UUID: UUIDs) {
        DOCTEST_CHECK(context.doesPrimitiveDataExist(UUID, "boundarylayer_conductance_out"));
        float g_bl;
        DOCTEST_CHECK_NOTHROW(context.getPrimitiveData(UUID, "boundarylayer_conductance_out", g_bl));
        DOCTEST_CHECK(g_bl == doctest::Approx(1.5f).epsilon(err_tol));
    }
}

DOCTEST_TEST_CASE("EnergyBalanceModel Canopy Airspace Mutually Exclusive With Air Energy Balance") {
    // Both models determine the within-canopy air state and share the canopy and reference heights, so enabling
    // both would silently let one overwrite the other's geometry.
    Context context;
    std::vector<uint> UUIDs = buildTestCanopy(context, 2, 2, 2.f, 0.1f);

    EnergyBalanceModel model_a(&context);
    model_a.disableMessages();
    DOCTEST_CHECK_NOTHROW(model_a.enableCanopyAirspaceModel(UUIDs, {}, 2.f, 4.f, 2.f, 1));
    DOCTEST_CHECK_THROWS(model_a.enableAirEnergyBalance(2.f, 4.f));

    EnergyBalanceModel model_b(&context);
    model_b.disableMessages();
    DOCTEST_CHECK_NOTHROW(model_b.enableAirEnergyBalance(2.f, 4.f));
    DOCTEST_CHECK_THROWS(model_b.enableCanopyAirspaceModel(UUIDs, {}, 2.f, 4.f, 2.f, 1));

    // Disabling the airspace model must release the restriction.
    EnergyBalanceModel model_c(&context);
    model_c.disableMessages();
    DOCTEST_CHECK_NOTHROW(model_c.enableCanopyAirspaceModel(UUIDs, {}, 2.f, 4.f, 2.f, 1));
    DOCTEST_CHECK_NOTHROW(model_c.disableCanopyAirspaceModel());
    DOCTEST_CHECK_NOTHROW(model_c.enableAirEnergyBalance(2.f, 4.f));
}

DOCTEST_TEST_CASE("EnergyBalanceModel Canopy Airspace Eddy Diffusivity Decay") {
    // Turbulent mixing is damped with depth into the canopy, so the conductance between layers must decrease
    // downward. The observable consequence is that the temperature gradient is concentrated near the bottom of the
    // canopy, where the air is least well ventilated, rather than being spread evenly across the layers.
    Context context;
    float Tref = 300.f;
    float canopy_height = 4.f;
    uint num_layers = 8;

    // Leaf area is spread uniformly with height so that the layers have near-equal thickness. Any asymmetry in the
    // resulting profile therefore comes from the conductance profile, not from the layer geometry.
    std::vector<uint> UUIDs = buildTestCanopy(context, 6, 24, canopy_height, 0.1f);
    context.setPrimitiveData(UUIDs, "radiation_flux_SW", 500.f);
    context.setPrimitiveData(UUIDs, "radiation_flux_LW", float(2.f * 5.67e-8 * pow(Tref, 4)));
    context.setPrimitiveData(UUIDs, "moisture_conductance", 0.f);
    context.setGlobalData("air_temperature_reference", Tref);
    context.setGlobalData("air_humidity_reference", 0.5f);
    context.setGlobalData("wind_speed_reference", 1.5f);

    EnergyBalanceModel model(&context);
    model.disableMessages();
    model.addRadiationBand("SW");
    model.addRadiationBand("LW");
    DOCTEST_CHECK_NOTHROW(model.enableCanopyAirspaceModel(UUIDs, {}, canopy_height, 6.f, 3.f, num_layers));
    DOCTEST_CHECK_NOTHROW(model.run());

    std::vector<float> T_layers;
    DOCTEST_CHECK_NOTHROW(context.getGlobalData("canopy_air_temperature_layers", T_layers));
    DOCTEST_CHECK(T_layers.size() == num_layers);

    // Temperature must still decrease upward everywhere.
    for (uint j = 0; j + 1 < num_layers; j++) {
        DOCTEST_CHECK(T_layers.at(j) > T_layers.at(j + 1));
    }

    // With conductance decaying downward, the temperature step across the lowest layer boundary must be larger than
    // the step across the highest one. A height-independent conductance would make these steps comparable.
    // Each layer boundary carries the heat released by every layer below it, so the flux through the topmost
    // boundary is the largest. Conductance decaying downward partly offsets this, but the flux dominates, and the
    // resulting temperature steps grow toward the canopy top.
    float step_bottom = T_layers.at(0) - T_layers.at(1);
    float step_top = T_layers.at(num_layers - 2) - T_layers.at(num_layers - 1);
    DOCTEST_CHECK(step_top > step_bottom);

    // The conductance profile must remain physical: every layer is warmer than the reference air, and the total
    // departure is bounded well away from a runaway value.
    DOCTEST_CHECK(T_layers.back() > Tref);
    DOCTEST_CHECK(T_layers.front() - Tref < 30.f);
}

// Sets up the leaf inputs shared by the represented-leaf-area tests: a hot, dry "sunlit" class and a cool, transpiring "shaded" class. The boundary-layer
// conductance is given explicitly so that the wind profile, which depends on primitive height, does not differ between canopies with different geometry.
static void setRepresentedLeafAreaTestInputs(Context &context, const std::vector<uint> &sunlit_UUIDs, const std::vector<uint> &shaded_UUIDs, float Tref) {
    context.setPrimitiveData(sunlit_UUIDs, "radiation_flux_SW", 900.f);
    context.setPrimitiveData(sunlit_UUIDs, "moisture_conductance", 0.02f);
    context.setPrimitiveData(shaded_UUIDs, "radiation_flux_SW", 40.f);
    context.setPrimitiveData(shaded_UUIDs, "moisture_conductance", 0.3f);
    std::vector<uint> all_UUIDs = sunlit_UUIDs;
    all_UUIDs.insert(all_UUIDs.end(), shaded_UUIDs.begin(), shaded_UUIDs.end());
    context.setPrimitiveData(all_UUIDs, "radiation_flux_LW", float(2.f * 5.67e-8 * pow(Tref, 4)));
    context.setPrimitiveData(all_UUIDs, "boundarylayer_conductance", 1.f);
    context.setGlobalData("air_temperature_reference", Tref);
    context.setGlobalData("air_humidity_reference", 0.4f);
    context.setGlobalData("wind_speed_reference", 1.f);
}

DOCTEST_TEST_CASE("EnergyBalanceModel Canopy Airspace Represented Leaf Area Matches Resolved Leaves") {
    // A canopy represented by one primitive per leaf class, each carrying the leaf area of its class as 'represented_leaf_area', must drive the canopy
    // airspace exactly as the resolved leaves do. The classes differ strongly in leaf area (2 vs 18 leaves) and in temperature, so weighting the two
    // representative primitives by their own (equal) surface area would warm the canopy air by several kelvin more than the resolved canopy.
    float Tref = 300.f;
    float canopy_height = 2.f;
    float LAI = 3.f;
    float leaf_size = 0.1f;
    uint N_sunlit = 2;
    uint N_shaded = 18;

    auto runAirspace = [&](Context &context, const std::vector<uint> &sunlit_UUIDs, const std::vector<uint> &shaded_UUIDs, float &T_canopy_air, float &RH_canopy_air, float &T_sunlit, float &T_shaded) {
        setRepresentedLeafAreaTestInputs(context, sunlit_UUIDs, shaded_UUIDs, Tref);
        std::vector<uint> all_UUIDs = sunlit_UUIDs;
        all_UUIDs.insert(all_UUIDs.end(), shaded_UUIDs.begin(), shaded_UUIDs.end());
        EnergyBalanceModel model(&context);
        model.disableMessages();
        model.addRadiationBand("SW");
        model.addRadiationBand("LW");
        model.enableCanopyAirspaceModel(all_UUIDs, {}, canopy_height, 4.f, LAI, 1);
        model.setCanopyAirspaceConvergence(1e-5f, 200);
        model.run(all_UUIDs);
        context.getGlobalData("canopy_air_temperature", T_canopy_air);
        context.getGlobalData("canopy_air_humidity", RH_canopy_air);
        context.getPrimitiveData(sunlit_UUIDs.front(), "temperature", T_sunlit);
        context.getPrimitiveData(shaded_UUIDs.front(), "temperature", T_shaded);
    };

    // Resolved canopy: every leaf is its own primitive, all at the same height.
    Context context_resolved;
    std::vector<uint> sunlit_resolved, shaded_resolved;
    for (uint i = 0; i < N_sunlit; i++) {
        sunlit_resolved.push_back(context_resolved.addPatch(make_vec3(0.2f * float(i), 0, 1.f), make_vec2(leaf_size, leaf_size)));
    }
    for (uint i = 0; i < N_shaded; i++) {
        shaded_resolved.push_back(context_resolved.addPatch(make_vec3(0.2f * float(i), 1.f, 1.f), make_vec2(leaf_size, leaf_size)));
    }
    float T_air_resolved, RH_air_resolved, T_sunlit_resolved, T_shaded_resolved;
    runAirspace(context_resolved, sunlit_resolved, shaded_resolved, T_air_resolved, RH_air_resolved, T_sunlit_resolved, T_shaded_resolved);

    // Represented canopy: one small primitive per class, carrying the leaf area of the whole class.
    Context context_represented;
    uint sunlit_proxy = context_represented.addPatch(make_vec3(0, 0, 1.f), make_vec2(0.01f, 0.01f));
    uint shaded_proxy = context_represented.addPatch(make_vec3(0, 1.f, 1.f), make_vec2(0.01f, 0.01f));
    context_represented.setPrimitiveData(sunlit_proxy, "represented_leaf_area", float(N_sunlit) * leaf_size * leaf_size);
    context_represented.setPrimitiveData(shaded_proxy, "represented_leaf_area", float(N_shaded) * leaf_size * leaf_size);
    float T_air_represented, RH_air_represented, T_sunlit_represented, T_shaded_represented;
    runAirspace(context_represented, {sunlit_proxy}, {shaded_proxy}, T_air_represented, RH_air_represented, T_sunlit_represented, T_shaded_represented);

    // The test is only meaningful if the two classes really differ and the canopy really changes its air. Most of the leaf area transpires and sits
    // below the air temperature, so the canopy humidifies its air strongly while its net sensible heat is small.
    DOCTEST_CHECK(T_sunlit_resolved - T_shaded_resolved > 5.f);
    DOCTEST_CHECK(RH_air_resolved - 0.4f > 0.03f);

    DOCTEST_CHECK(T_air_represented == doctest::Approx(T_air_resolved).epsilon(1e-5));
    DOCTEST_CHECK(RH_air_represented == doctest::Approx(RH_air_resolved).epsilon(1e-4));
    DOCTEST_CHECK(T_sunlit_represented == doctest::Approx(T_sunlit_resolved).epsilon(1e-5));
    DOCTEST_CHECK(T_shaded_represented == doctest::Approx(T_shaded_resolved).epsilon(1e-5));
}

DOCTEST_TEST_CASE("EnergyBalanceModel Canopy Airspace Represented Leaf Area Equal To Primitive Area Is Unchanged") {
    // Setting 'represented_leaf_area' to each primitive's own surface area must reproduce the default weighting exactly.
    float Tref = 300.f;
    auto runCanopy = [&](bool set_represented_area, float &T_canopy_air, float &T_leaf) {
        Context context;
        std::vector<uint> UUIDs = buildTestCanopy(context, 4, 3, 2.f, 0.1f);
        std::vector<uint> sunlit_UUIDs(UUIDs.begin(), UUIDs.begin() + 4);
        std::vector<uint> shaded_UUIDs(UUIDs.begin() + 4, UUIDs.end());
        setRepresentedLeafAreaTestInputs(context, sunlit_UUIDs, shaded_UUIDs, Tref);
        if (set_represented_area) {
            for (uint UUID: UUIDs) {
                context.setPrimitiveData(UUID, "represented_leaf_area", context.getPrimitiveArea(UUID));
            }
        }
        EnergyBalanceModel model(&context);
        model.disableMessages();
        model.addRadiationBand("SW");
        model.addRadiationBand("LW");
        model.enableCanopyAirspaceModel(UUIDs, {}, 2.f, 4.f, 3.f, 1);
        model.run(UUIDs);
        context.getGlobalData("canopy_air_temperature", T_canopy_air);
        context.getPrimitiveData(UUIDs.front(), "temperature", T_leaf);
    };

    float T_air_default, T_leaf_default, T_air_represented, T_leaf_represented;
    runCanopy(false, T_air_default, T_leaf_default);
    runCanopy(true, T_air_represented, T_leaf_represented);
    DOCTEST_CHECK(T_air_represented == T_air_default);
    DOCTEST_CHECK(T_leaf_represented == T_leaf_default);
}

DOCTEST_TEST_CASE("EnergyBalanceModel Canopy Airspace Represented Leaf Area Validation") {
    // Mixing primitives with and without 'represented_leaf_area' would weight them on incompatible bases, and a canopy with no represented leaf area
    // has nothing to exchange with the air, so both must fail rather than produce a canopy air state.
    float Tref = 300.f;
    auto makeModelAndRun = [&](const std::vector<float> &represented_areas) {
        Context context;
        std::vector<uint> UUIDs = buildTestCanopy(context, 2, 1, 2.f, 0.1f);
        setRepresentedLeafAreaTestInputs(context, {UUIDs.at(0)}, {UUIDs.at(1)}, Tref);
        for (size_t i = 0; i < represented_areas.size(); i++) {
            context.setPrimitiveData(UUIDs.at(i), "represented_leaf_area", represented_areas.at(i));
        }
        EnergyBalanceModel model(&context);
        model.disableMessages();
        model.addRadiationBand("SW");
        model.addRadiationBand("LW");
        model.enableCanopyAirspaceModel(UUIDs, {}, 2.f, 4.f, 3.f, 1);
        model.run(UUIDs);
    };

    // Only one of the two primitives carries the label.
    DOCTEST_CHECK_THROWS(makeModelAndRun({0.01f}));
    // No represented leaf area at all.
    DOCTEST_CHECK_THROWS(makeModelAndRun({0.f, 0.f}));
    // Negative leaf area.
    DOCTEST_CHECK_THROWS(makeModelAndRun({0.01f, -0.01f}));
    // A class with zero leaf area, such as a fully sunlit crown's shaded class, is valid.
    DOCTEST_CHECK_NOTHROW(makeModelAndRun({0.01f, 0.f}));
}

DOCTEST_TEST_CASE("EnergyBalanceModel Canopy Airspace Ground Height") {
    // Without ground primitives the ground is taken at the lowest canopy primitive. Primitives that stand in for the leaves of a crown sit at the crown
    // center, so the ground height must be settable: a primitive at the canopy top must then receive the canopy-top wind speed, not the wind speed at the
    // canopy floor.
    float canopy_height = 4.f;
    float LAI = 3.f;
    auto setInputs = [](Context &context, const std::vector<uint> &UUIDs) {
        context.setPrimitiveData(UUIDs, "radiation_flux_SW", 100.f);
        context.setGlobalData("air_temperature_reference", 300.f);
        context.setGlobalData("air_humidity_reference", 0.5f);
        context.setGlobalData("wind_speed_reference", 3.f);
    };

    // Reference: a primitive at the ground puts the ground at z = 0, so the primitive at the canopy top gets the canopy-top wind speed.
    Context context_reference;
    uint UUID_top_reference = context_reference.addPatch(make_vec3(0, 0, canopy_height), make_vec2(0.1f, 0.1f));
    uint UUID_ground_reference = context_reference.addPatch(make_vec3(0, 0, 0.f), make_vec2(0.1f, 0.1f));
    std::vector<uint> UUIDs_reference = {UUID_top_reference, UUID_ground_reference};
    setInputs(context_reference, UUIDs_reference);
    EnergyBalanceModel model_reference(&context_reference);
    model_reference.disableMessages();
    model_reference.addRadiationBand("SW");
    model_reference.enableCanopyAirspaceModel(UUIDs_reference, {}, canopy_height, 6.f, LAI, 1);
    model_reference.run(UUIDs_reference);
    float U_canopy_top;
    context_reference.getPrimitiveData(UUID_top_reference, "wind_speed", U_canopy_top);

    // A single primitive at the canopy top, with the ground height set.
    Context context;
    uint UUID_top = context.addPatch(make_vec3(0, 0, canopy_height), make_vec2(0.1f, 0.1f));
    setInputs(context, {UUID_top});
    EnergyBalanceModel model(&context);
    model.disableMessages();
    model.addRadiationBand("SW");
    model.enableCanopyAirspaceModel({UUID_top}, {}, canopy_height, 6.f, LAI, 1);
    model.setCanopyAirspaceGroundHeight(0.f);
    model.run(std::vector<uint>{UUID_top});
    float U_top;
    context.getPrimitiveData(UUID_top, "wind_speed", U_top);

    DOCTEST_CHECK(U_top == doctest::Approx(U_canopy_top).epsilon(1e-5));
    // Without the ground height, the lone primitive would be taken as the ground.
    DOCTEST_CHECK(U_top > 1.5f * U_canopy_top * std::exp(-0.5f * LAI));
}

DOCTEST_TEST_CASE("EnergyBalanceModel Canopy Airspace Heights Are Measured From The Ground Primitives") {
    // The canopy height is measured from the ground, so the within-canopy wind profile must be too. For a tree canopy whose lowest leaves are well above
    // the ground, a leaf at the canopy top must receive the canopy-top wind speed, and a leaf halfway up the canopy the profile value for that height.
    float canopy_height = 2.f;
    float LAI = 3.f;
    auto setInputs = [](Context &context, const std::vector<uint> &UUIDs) {
        context.setPrimitiveData(UUIDs, "radiation_flux_SW", 100.f);
        context.setGlobalData("air_temperature_reference", 300.f);
        context.setGlobalData("air_humidity_reference", 0.5f);
        context.setGlobalData("wind_speed_reference", 3.f);
    };

    // Canopy-top wind speed, from a canopy whose foliage reaches the ground.
    Context context_reference;
    uint UUID_top_reference = context_reference.addPatch(make_vec3(0, 0, canopy_height), make_vec2(0.1f, 0.1f));
    uint UUID_bottom_reference = context_reference.addPatch(make_vec3(0, 0, 0.f), make_vec2(0.1f, 0.1f));
    std::vector<uint> UUIDs_reference = {UUID_top_reference, UUID_bottom_reference};
    setInputs(context_reference, UUIDs_reference);
    EnergyBalanceModel model_reference(&context_reference);
    model_reference.disableMessages();
    model_reference.addRadiationBand("SW");
    model_reference.enableCanopyAirspaceModel(UUIDs_reference, {}, canopy_height, 4.f, LAI, 1);
    model_reference.run(UUIDs_reference);
    float U_canopy_top;
    context_reference.getPrimitiveData(UUID_top_reference, "wind_speed", U_canopy_top);

    // Tree canopy: leaves between 1 m and the canopy top, above a ground tile at z = 0.
    Context context;
    uint UUID_top = context.addPatch(make_vec3(0, 0, canopy_height), make_vec2(0.1f, 0.1f));
    uint UUID_middle = context.addPatch(make_vec3(0, 0, 0.5f * canopy_height), make_vec2(0.1f, 0.1f));
    std::vector<uint> leaves = {UUID_top, UUID_middle};
    std::vector<uint> ground = context.addTile(make_vec3(0, 0, 0), make_vec2(2.f, 2.f), nullrotation, make_int2(2, 2));
    std::vector<uint> all_UUIDs = leaves;
    all_UUIDs.insert(all_UUIDs.end(), ground.begin(), ground.end());
    setInputs(context, all_UUIDs);
    EnergyBalanceModel model(&context);
    model.disableMessages();
    model.addRadiationBand("SW");
    model.enableCanopyAirspaceModel(leaves, ground, canopy_height, 4.f, LAI, 1);
    model.run(all_UUIDs);
    float U_top, U_middle;
    context.getPrimitiveData(UUID_top, "wind_speed", U_top);
    context.getPrimitiveData(UUID_middle, "wind_speed", U_middle);

    DOCTEST_CHECK(U_top == doctest::Approx(U_canopy_top).epsilon(1e-5));
    DOCTEST_CHECK(U_middle == doctest::Approx(U_canopy_top * std::exp(-0.5f * LAI * 0.5f)).epsilon(1e-5));
}
