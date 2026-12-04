#include "SimpleCanopyModel.h"

#define DOCTEST_CONFIG_IMPLEMENT
#include <doctest.h>

#include <cmath>
#include <random>
#include <vector>

using namespace helios;

namespace {

// Add ~N small leaf patches uniformly distributed inside a known rect-prism volume
// centered at `center` with half-extents `half_extents` (axis-aligned). Returns the
// resulting UUIDs. Patch sizes are intentionally tiny so the leaf centroid coincides
// with the sample point and orientations are randomised (planophile-ish).
std::vector<uint> populateBoxLeaves(Context &context, vec3 center, vec3 half_extents,
                                    int N, uint seed) {
    std::vector<uint> UUIDs;
    UUIDs.reserve(N);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> ux(-1.f, 1.f);
    std::uniform_real_distribution<float> uphi(0.f, float(2.0 * M_PI));
    std::uniform_real_distribution<float> utheta(0.f, float(0.5 * M_PI));

    for (int i = 0; i < N; ++i) {
        const vec3 pos = make_vec3(center.x + ux(rng) * half_extents.x,
                                   center.y + ux(rng) * half_extents.y,
                                   center.z + ux(rng) * half_extents.z);
        const SphericalCoord rot = make_SphericalCoord(utheta(rng), uphi(rng));
        const vec2 sz = make_vec2(0.02f, 0.02f);
        UUIDs.push_back(context.addPatch(pos, sz, rot));
    }
    return UUIDs;
}

// Add ~N small leaf patches uniformly distributed inside an axis-aligned ellipsoid.
std::vector<uint> populateEllipsoidLeaves(Context &context, vec3 center, vec3 radii,
                                          int N, uint seed) {
    std::vector<uint> UUIDs;
    UUIDs.reserve(N);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> ucube(-1.f, 1.f);
    std::uniform_real_distribution<float> uphi(0.f, float(2.0 * M_PI));
    std::uniform_real_distribution<float> utheta(0.f, float(0.5 * M_PI));

    int placed = 0;
    while (placed < N) {
        const float u = ucube(rng), v = ucube(rng), w = ucube(rng);
        if (u * u + v * v + w * w > 1.f) continue;
        const vec3 pos = make_vec3(center.x + u * radii.x,
                                   center.y + v * radii.y,
                                   center.z + w * radii.z);
        const SphericalCoord rot = make_SphericalCoord(utheta(rng), uphi(rng));
        const vec2 sz = make_vec2(0.02f, 0.02f);
        UUIDs.push_back(context.addPatch(pos, sz, rot));
        ++placed;
    }
    return UUIDs;
}

}  // namespace

DOCTEST_TEST_CASE("SimpleCanopyModel envelope fit - rect prism on known box") {
    Context context;
    PlantArchitecture pa(&context);

    const vec3 true_center = make_vec3(5.f, 3.f, 1.5f);
    const vec3 true_half = make_vec3(2.f, 1.f, 1.5f);
    std::vector<uint> leaf_UUIDs = populateBoxLeaves(context, true_center, true_half, 600, 42u);

    SimpleCanopyModel scm(&context, &pa);
    scm.disableMessages();
    scm.setEnvelopeSizing(EnvelopeSizing::PERCENTILE_TRIM);
    CrownEnvelope env = scm.fitCrownEnvelopeFromUUIDs(101u, leaf_UUIDs,
                                                     EnvelopeShape::RECT_PRISM, 2.5f);

    DOCTEST_CHECK(env.valid);
    DOCTEST_CHECK(env.plantID == 101u);
    DOCTEST_CHECK(env.shape == EnvelopeShape::RECT_PRISM);

    // Center within 5 cm of truth on each axis.
    DOCTEST_CHECK(std::fabs(env.center.x - true_center.x) < 0.05f);
    DOCTEST_CHECK(std::fabs(env.center.y - true_center.y) < 0.05f);
    DOCTEST_CHECK(std::fabs(env.center.z - true_center.z) < 0.05f);

    // Trimmed half-extents should sit inside [0.93 * true_half, 1.05 * true_half] for ~2.5%
    // trim of a uniform distribution (analytic shrinkage ~5%). Allow generous bounds.
    const float a_max = std::max({env.half_extents.x, env.half_extents.y, env.half_extents.z});
    const float a_min = std::min({env.half_extents.x, env.half_extents.y, env.half_extents.z});
    DOCTEST_CHECK(a_max < 2.1f);
    DOCTEST_CHECK(a_min > 0.85f);

    // The horizontal rotation should be near 0 (true box is axis aligned).
    const float phi_wrap = std::fmod(std::fabs(env.rotation_phi), float(0.5 * M_PI));
    const float phi_dist = std::min(phi_wrap, float(0.5 * M_PI) - phi_wrap);
    DOCTEST_CHECK(phi_dist < 0.1f);

    // Leaf-area density ~ N * patch_area / V_envelope; sanity check: > 0 and finite.
    DOCTEST_CHECK(env.leaf_area_density > 0.f);
    DOCTEST_CHECK(std::isfinite(env.leaf_area_density));
}

DOCTEST_TEST_CASE("SimpleCanopyModel envelope fit - rogue branch is rejected") {
    Context context;
    PlantArchitecture pa(&context);

    const vec3 true_center = make_vec3(0.f, 0.f, 1.0f);
    const vec3 true_half = make_vec3(1.5f, 1.5f, 1.0f);
    std::vector<uint> leaf_UUIDs = populateBoxLeaves(context, true_center, true_half, 600, 7u);

    // Add 5 rogue leaves +20 m in +x. Without trimming, half_extents.x would balloon to ~11.
    for (int i = 0; i < 5; ++i) {
        const vec3 pos = make_vec3(20.f + 0.01f * float(i), 0.f, 1.f);
        const vec2 sz = make_vec2(0.02f, 0.02f);
        leaf_UUIDs.push_back(context.addPatch(pos, sz, make_SphericalCoord(0.f, 0.f)));
    }

    SimpleCanopyModel scm(&context, &pa);
    scm.disableMessages();
    scm.setEnvelopeSizing(EnvelopeSizing::PERCENTILE_TRIM);
    CrownEnvelope env_trim = scm.fitCrownEnvelopeFromUUIDs(202u, leaf_UUIDs,
                                                          EnvelopeShape::RECT_PRISM, 2.5f);

    DOCTEST_CHECK(env_trim.valid);
    // X half-extent must NOT track the rogues — should still be ~1.5 m, not ~11 m.
    DOCTEST_CHECK(env_trim.half_extents.x < 2.0f);
    // Center should not be dragged far toward the rogues.
    DOCTEST_CHECK(std::fabs(env_trim.center.x - true_center.x) < 0.3f);

    // Verify the un-trimmed (0-percentile) fit DOES get distorted, demonstrating that
    // trimming actually does the work.
    SimpleCanopyModel scm2(&context, &pa);
    scm2.disableMessages();
    scm2.setEnvelopeSizing(EnvelopeSizing::PERCENTILE_TRIM);
    CrownEnvelope env_raw = scm2.fitCrownEnvelopeFromUUIDs(303u, leaf_UUIDs,
                                                          EnvelopeShape::RECT_PRISM, 0.f);
    DOCTEST_CHECK(env_raw.half_extents.x > 5.0f);  // ballooned

    // Moment-matched sizing is not robust to such outliers: under 1% of the leaf area 20 m away
    // more than doubles the x half-extent.
    SimpleCanopyModel scm3(&context, &pa);
    scm3.disableMessages();
    scm3.setEnvelopeSizing(EnvelopeSizing::MOMENT_MATCHED);
    const CrownEnvelope env_moment = scm3.fitCrownEnvelopeFromUUIDs(304u, leaf_UUIDs, EnvelopeShape::RECT_PRISM);
    DOCTEST_CHECK(env_moment.half_extents.x > 3.0f);
}

DOCTEST_TEST_CASE("SimpleCanopyModel envelope fit - ellipsoid on known sphere") {
    Context context;
    PlantArchitecture pa(&context);

    const vec3 true_center = make_vec3(-2.f, 4.f, 2.0f);
    const vec3 true_radii = make_vec3(1.2f, 0.8f, 1.5f);
    std::vector<uint> leaf_UUIDs = populateEllipsoidLeaves(context, true_center, true_radii, 800, 99u);

    SimpleCanopyModel scm(&context, &pa);
    scm.disableMessages();
    CrownEnvelope env = scm.fitCrownEnvelopeFromUUIDs(401u, leaf_UUIDs,
                                                     EnvelopeShape::ELLIPSOID, 2.5f);

    DOCTEST_CHECK(env.valid);
    DOCTEST_CHECK(env.shape == EnvelopeShape::ELLIPSOID);
    DOCTEST_CHECK(std::fabs(env.center.x - true_center.x) < 0.1f);
    DOCTEST_CHECK(std::fabs(env.center.y - true_center.y) < 0.1f);
    DOCTEST_CHECK(std::fabs(env.center.z - true_center.z) < 0.1f);

    // Trimmed semi-axes should be within ~15% of the true radii.
    // (For uniform-fill ellipsoids, the marginal distribution along each axis is the
    //  semi-circle PDF, so the 2.5/97.5 percentiles approximate the true radii.)
    std::vector<float> sorted_extents = {env.half_extents.x, env.half_extents.y, env.half_extents.z};
    std::vector<float> sorted_truth = {true_radii.x, true_radii.y, true_radii.z};
    std::sort(sorted_extents.begin(), sorted_extents.end());
    std::sort(sorted_truth.begin(), sorted_truth.end());
    for (int i = 0; i < 3; ++i) {
        DOCTEST_CHECK(sorted_extents[i] > 0.6f * sorted_truth[i]);
        DOCTEST_CHECK(sorted_extents[i] < 1.2f * sorted_truth[i]);
    }
}

DOCTEST_TEST_CASE("SimpleCanopyModel envelope fit - invalidate and refit") {
    Context context;
    PlantArchitecture pa(&context);

    const vec3 true_center = make_vec3(0.f, 0.f, 1.f);
    const vec3 true_half = make_vec3(1.f, 1.f, 1.f);
    std::vector<uint> leaf_UUIDs = populateBoxLeaves(context, true_center, true_half, 200, 1u);

    SimpleCanopyModel scm(&context, &pa);
    scm.disableMessages();
    CrownEnvelope env = scm.fitCrownEnvelopeFromUUIDs(501u, leaf_UUIDs,
                                                     EnvelopeShape::RECT_PRISM, 2.5f);
    DOCTEST_CHECK(env.valid);
    DOCTEST_CHECK(scm.getAllCrownEnvelopes().size() == 1u);

    scm.invalidate(501u);
    DOCTEST_CHECK(scm.getAllCrownEnvelopes().empty());

    // Refitting succeeds.
    CrownEnvelope env2 = scm.fitCrownEnvelopeFromUUIDs(501u, leaf_UUIDs,
                                                      EnvelopeShape::RECT_PRISM, 2.5f);
    DOCTEST_CHECK(env2.valid);
}

DOCTEST_TEST_CASE("SimpleCanopyModel envelope fit - leaves deleted from the Context are left out") {
    // Trimming a plant (e.g. hedging) by deleting leaf objects from the Context leaves their IDs in
    // PlantArchitecture's leaf lists; the fit must use only the leaves that still exist.
    Context context;
    PlantArchitecture pa(&context);
    pa.loadPlantModelFromLibrary("bean");
    const uint plantID = pa.buildPlantInstanceFromLibrary(make_vec3(0.f, 0.f, 0.f), 30.f);
    const std::vector<uint> leaf_objIDs = pa.getPlantLeafObjectIDs(plantID);
    DOCTEST_REQUIRE(leaf_objIDs.size() > 4);

    SimpleCanopyModel scm(&context, &pa);
    scm.disableMessages();
    scm.fitCrownEnvelopes(std::vector<uint>{plantID}, EnvelopeShape::ELLIPSOID);
    const float full_leaf_area = scm.getCrownEnvelope(plantID).leaf_area_total;

    const float removed_area = context.getObjectArea(leaf_objIDs.front());
    context.deleteObject(leaf_objIDs.front());
    DOCTEST_CHECK_NOTHROW(scm.fitCrownEnvelopes(std::vector<uint>{plantID}, EnvelopeShape::ELLIPSOID));
    DOCTEST_CHECK(scm.getCrownEnvelope(plantID).leaf_area_total == doctest::Approx(full_leaf_area - removed_area).epsilon(1e-4));
}

DOCTEST_TEST_CASE("SimpleCanopyModel envelope fit - plantID-vector overload (additive, selective)") {
    Context context;
    PlantArchitecture pa(&context);
    DOCTEST_CHECK_NOTHROW(pa.loadPlantModelFromLibrary("bean"));
    const uint plantID_A = pa.buildPlantInstanceFromLibrary(make_vec3(0.f, 0.f, 0.f), 30.f);
    const uint plantID_B = pa.buildPlantInstanceFromLibrary(make_vec3(0.5f, 0.f, 0.f), 30.f);

    SimpleCanopyModel scm(&context, &pa);
    scm.disableMessages();

    // Fit only plant A; B must remain unfit.
    scm.fitCrownEnvelopes(std::vector<uint>{plantID_A}, EnvelopeShape::RECT_PRISM, 2.5f);
    DOCTEST_CHECK(scm.getAllCrownEnvelopes().size() == 1u);
    DOCTEST_CHECK(scm.getCrownEnvelope(plantID_A).valid);
    DOCTEST_CHECK_THROWS(static_cast<void>(scm.getCrownEnvelope(plantID_B)));

    // Now fit B additively; A must remain.
    scm.fitCrownEnvelopes(std::vector<uint>{plantID_B}, EnvelopeShape::RECT_PRISM, 2.5f);
    DOCTEST_CHECK(scm.getAllCrownEnvelopes().size() == 2u);
    DOCTEST_CHECK(scm.getCrownEnvelope(plantID_A).valid);
    DOCTEST_CHECK(scm.getCrownEnvelope(plantID_B).valid);

    // Bogus plantID must throw.
    DOCTEST_CHECK_THROWS(scm.fitCrownEnvelopes(std::vector<uint>{99999u},
                                               EnvelopeShape::RECT_PRISM, 2.5f));

    // All-plants overload must clear and refit (no leftover stale entries from extra IDs).
    scm.fitCrownEnvelopes(EnvelopeShape::ELLIPSOID, 2.5f);
    DOCTEST_CHECK(scm.getAllCrownEnvelopes().size() == 2u);
    DOCTEST_CHECK(scm.getCrownEnvelope(plantID_A).shape == EnvelopeShape::ELLIPSOID);
    DOCTEST_CHECK(scm.getCrownEnvelope(plantID_B).shape == EnvelopeShape::ELLIPSOID);
}

DOCTEST_TEST_CASE("SimpleCanopyModel envelope fit - moment-matched sizing recovers uniformly filled shapes") {
    // Leaf area spread uniformly through a known ellipsoid or box has exactly the variance
    // the moment-matched fit assumes, so the fit must recover the true center and
    // half-extents up to sampling noise, independent of the trim argument.
    Context context;
    PlantArchitecture pa(&context);

    SimpleCanopyModel scm(&context, &pa);
    scm.disableMessages();
    DOCTEST_CHECK(scm.getEnvelopeSizing() == EnvelopeSizing::PERCENTILE_TRIM);
    scm.setEnvelopeSizing(EnvelopeSizing::MOMENT_MATCHED);
    DOCTEST_CHECK(scm.getEnvelopeSizing() == EnvelopeSizing::MOMENT_MATCHED);

    auto sorted = [](const vec3 &v) {
        std::vector<float> out = {v.x, v.y, v.z};
        std::sort(out.begin(), out.end());
        return out;
    };

    const vec3 ellipsoid_center = make_vec3(-2.f, 4.f, 2.f);
    const vec3 ellipsoid_radii = make_vec3(1.2f, 0.8f, 1.5f);
    const std::vector<uint> ellipsoid_leaves = populateEllipsoidLeaves(context, ellipsoid_center, ellipsoid_radii, 6000, 7u);
    for (float trim : {0.f, 2.5f, 10.f}) {
        scm.invalidateAll();
        const CrownEnvelope env = scm.fitCrownEnvelopeFromUUIDs(601u, ellipsoid_leaves, EnvelopeShape::ELLIPSOID, trim);
        DOCTEST_REQUIRE(env.valid);
        DOCTEST_CHECK(std::fabs(env.center.x - ellipsoid_center.x) < 0.03f);
        DOCTEST_CHECK(std::fabs(env.center.y - ellipsoid_center.y) < 0.03f);
        DOCTEST_CHECK(std::fabs(env.center.z - ellipsoid_center.z) < 0.03f);
        const std::vector<float> fit = sorted(env.half_extents);
        const std::vector<float> truth = sorted(ellipsoid_radii);
        for (int i = 0; i < 3; ++i) {
            DOCTEST_CHECK(fit[i] == doctest::Approx(truth[i]).epsilon(0.03));
        }
    }

    const vec3 box_center = make_vec3(3.f, -1.f, 1.f);
    const vec3 box_half = make_vec3(1.5f, 0.6f, 0.9f);
    const std::vector<uint> box_leaves = populateBoxLeaves(context, box_center, box_half, 6000, 8u);
    const CrownEnvelope box = scm.fitCrownEnvelopeFromUUIDs(602u, box_leaves, EnvelopeShape::RECT_PRISM, 2.5f);
    DOCTEST_REQUIRE(box.valid);
    DOCTEST_CHECK(std::fabs(box.center.x - box_center.x) < 0.03f);
    DOCTEST_CHECK(std::fabs(box.center.y - box_center.y) < 0.03f);
    DOCTEST_CHECK(std::fabs(box.center.z - box_center.z) < 0.03f);
    const std::vector<float> fit = sorted(box.half_extents);
    const std::vector<float> truth = sorted(box_half);
    for (int i = 0; i < 3; ++i) {
        DOCTEST_CHECK(fit[i] == doctest::Approx(truth[i]).epsilon(0.03));
    }
}

DOCTEST_TEST_CASE("SimpleCanopyModel group envelope - one envelope per row, results split by leaf area") {
    // Three plants fill adjacent unit boxes along x with leaf area in the ratio 1:2:3, so
    // together they fill a 3 x 1 x 1 m row. The group envelope must span the whole row,
    // and the per-plant results must divide the group's absorbed power in that ratio.
    Context context;
    PlantArchitecture pa(&context);

    const std::vector<uint> plantIDs = {701u, 702u, 703u};
    std::vector<std::vector<uint>> leaves(3);
    for (int i = 0; i < 3; ++i) {
        leaves[i] = populateBoxLeaves(context, make_vec3(float(i) - 1.f, 0.f, 1.f), make_vec3(0.5f, 0.5f, 0.5f), 1000 * (i + 1), 20u + uint(i));
    }
    std::vector<uint> all_leaves;
    for (const std::vector<uint> &plant_leaves : leaves) {
        all_leaves.insert(all_leaves.end(), plant_leaves.begin(), plant_leaves.end());
    }

    const vec3 sun = normalize(make_vec3(0.3f, 0.4f, 1.f));
    auto configure = [&](SimpleCanopyModel &scm) {
        scm.disableMessages();
        scm.setEnvelopeSizing(EnvelopeSizing::MOMENT_MATCHED);
        scm.setSamplingMode(SamplingMode::CANOPY_WIDE);
        scm.setCanopyWideRays(100000);
        scm.setCanopyWideDiffuseRays(20000);
        scm.setBand("PAR", 0.f, 0.f, 0.f);
    };

    SimpleCanopyModel grouped(&context, &pa);
    configure(grouped);
    const CrownEnvelope env = grouped.fitGroupEnvelopeFromUUIDs(plantIDs, leaves, EnvelopeShape::RECT_PRISM);
    DOCTEST_REQUIRE(env.valid);
    DOCTEST_CHECK(env.plantID == 701u);
    // Non-uniform leaf density along the row widens the fit slightly beyond 1.5 m.
    const float half_long = std::max(env.half_extents.x, env.half_extents.y);
    const float half_short = std::min(env.half_extents.x, env.half_extents.y);
    DOCTEST_CHECK(half_long > 1.3f);
    DOCTEST_CHECK(half_long < 1.6f);
    DOCTEST_CHECK(half_short == doctest::Approx(0.5f).epsilon(0.05));
    DOCTEST_CHECK(grouped.getAllCrownEnvelopes().size() == 1u);
    DOCTEST_CHECK(grouped.getCrownEnvelope(703u).plantID == 701u);

    grouped.run("PAR", sun, 800.f, 200.f);
    std::vector<uint> with_results = grouped.getPlantIDsWithResults();
    DOCTEST_CHECK(with_results == plantIDs);

    // The same leaves fit as one plant give the same envelope and so the same totals.
    SimpleCanopyModel single(&context, &pa);
    configure(single);
    DOCTEST_REQUIRE(single.fitCrownEnvelopeFromUUIDs(799u, all_leaves, EnvelopeShape::RECT_PRISM).valid);
    single.run("PAR", sun, 800.f, 200.f);
    const CrownResult whole = single.getCrownResult(799u);

    double Q_direct_sum = 0.0, Q_diffuse_sum = 0.0;
    for (int i = 0; i < 3; ++i) {
        const CrownResult r = grouped.getCrownResult(plantIDs[i]);
        const double share = double(i + 1) / 6.0;
        DOCTEST_CHECK(r.Q_abs_direct == doctest::Approx(share * whole.Q_abs_direct).epsilon(1e-3));
        DOCTEST_CHECK(r.Q_abs_diffuse == doctest::Approx(share * whole.Q_abs_diffuse).epsilon(1e-3));
        DOCTEST_CHECK(r.f_sun == doctest::Approx(whole.f_sun).epsilon(1e-5));
        DOCTEST_CHECK(r.Q_abs_sunlit == doctest::Approx(whole.Q_abs_sunlit).epsilon(1e-4));
        DOCTEST_CHECK(r.Q_abs_shaded == doctest::Approx(whole.Q_abs_shaded).epsilon(1e-4));
        DOCTEST_CHECK(grouped.getCrownSunlitFraction_alt(plantIDs[i]) == doctest::Approx(single.getCrownSunlitFraction_alt(799u)).epsilon(1e-4));
        Q_direct_sum += r.Q_abs_direct;
        Q_diffuse_sum += r.Q_abs_diffuse;
    }
    DOCTEST_CHECK(Q_direct_sum == doctest::Approx(whole.Q_abs_direct).epsilon(1e-4));
    DOCTEST_CHECK(Q_diffuse_sum == doctest::Approx(whole.Q_abs_diffuse).epsilon(1e-4));
    DOCTEST_CHECK(grouped.getCanopyAbsorbedPerGroundArea() == doctest::Approx(single.getCanopyAbsorbedPerGroundArea()).epsilon(1e-4));

    // A grouped plant cannot be refit or replaced on its own...
    DOCTEST_CHECK_THROWS(static_cast<void>(grouped.fitCrownEnvelopeFromUUIDs(702u, leaves[1], EnvelopeShape::RECT_PRISM)));
    DOCTEST_CHECK_THROWS(grouped.setCrownEnvelope(env));
    DOCTEST_CHECK_THROWS(static_cast<void>(grouped.fitGroupEnvelopeFromUUIDs({702u, 703u}, {leaves[1], leaves[2]}, EnvelopeShape::RECT_PRISM)));
    DOCTEST_CHECK_THROWS(static_cast<void>(grouped.fitGroupEnvelopeFromUUIDs({701u, 701u}, {leaves[0], leaves[0]}, EnvelopeShape::RECT_PRISM)));
    DOCTEST_CHECK_THROWS(static_cast<void>(grouped.fitGroupEnvelopeFromUUIDs({701u, 702u}, {leaves[0]}, EnvelopeShape::RECT_PRISM)));
    // ...but the whole group can be refit.
    DOCTEST_CHECK(grouped.fitGroupEnvelopeFromUUIDs(plantIDs, leaves, EnvelopeShape::ELLIPSOID).shape == EnvelopeShape::ELLIPSOID);

    // Invalidating any member drops the whole group.
    grouped.invalidate(702u);
    DOCTEST_CHECK(grouped.getAllCrownEnvelopes().empty());
    DOCTEST_CHECK(grouped.getPlantIDsWithResults().empty());
    DOCTEST_CHECK_THROWS(static_cast<void>(grouped.getCrownEnvelope(701u)));
    DOCTEST_CHECK(grouped.fitCrownEnvelopeFromUUIDs(702u, leaves[1], EnvelopeShape::RECT_PRISM).valid);
}

DOCTEST_TEST_CASE("SimpleCanopyModel envelope fit - too few leaves yields invalid") {
    Context context;
    PlantArchitecture pa(&context);

    std::vector<uint> too_few;
    for (int i = 0; i < 3; ++i) {
        too_few.push_back(context.addPatch(make_vec3(float(i), 0.f, 1.f),
                                           make_vec2(0.02f, 0.02f),
                                           make_SphericalCoord(0.f, 0.f)));
    }

    SimpleCanopyModel scm(&context, &pa);
    scm.disableMessages();
    CrownEnvelope env = scm.fitCrownEnvelopeFromUUIDs(601u, too_few,
                                                     EnvelopeShape::RECT_PRISM, 2.5f);
    DOCTEST_CHECK_FALSE(env.valid);
}

namespace {

// Build a "bare" CrownEnvelope of the requested shape & dimensions, ready for
// computePathLengthDistributions tests without needing to fit from leaves.
CrownEnvelope makeBareEnvelope(uint plantID, EnvelopeShape shape, vec3 center,
                               vec3 half_extents, float rotation_phi) {
    CrownEnvelope env;
    env.plantID = plantID;
    env.center = center;
    env.half_extents = half_extents;
    env.rotation_phi = rotation_phi;
    env.shape = shape;
    env.leaf_area_total = 1.f;        // not used in Phase 2
    env.leaf_area_density = 1.f;      // not used in Phase 2
    env.G_zenith = 0.5f;              // not used in Phase 2
    env.leaf_angle_distribution = LeafAngleDistribution::SPHERICAL;
    env.valid = true;
    return env;
}

}  // namespace

DOCTEST_TEST_CASE("SimpleCanopyModel path-length distribution - spherical envelope analytic") {
    // Analytic single-crown PDF for a sphere of radius R, parallel ray field:
    //   p_D(r) = r / (2 R^2)  for  r in [0, 2R]    (Bailey 2025 AFM Eq. 5)
    Context context;
    PlantArchitecture pa(&context);
    SimpleCanopyModel scm(&context, &pa);
    scm.disableMessages();

    const float R = 1.0f;
    scm.setCrownEnvelope(makeBareEnvelope(701u, EnvelopeShape::ELLIPSOID,
                                           make_vec3(0.f, 0.f, 5.f),
                                           make_vec3(R, R, R), 0.f));

    // Vertical sun.
    scm.computePathLengthDistributions(make_vec3(0.f, 0.f, 1.f),
                                       /*N_rays=*/200000, /*N_bins=*/40);

    std::vector<float> pdf = scm.getPathLengthPDF(701u);
    std::vector<float> edges = scm.getPathLengthBinEdges(701u);
    DOCTEST_REQUIRE(pdf.size() == 40u);
    DOCTEST_REQUIRE(edges.size() == 41u);

    // Compare against analytic for bins whose centre is well inside (0, 2R).
    // Skip the last 2 bins (PDF drops sharply at r=2R for a sphere; finite-N rounding).
    const float peak_analytic = 2.f * R / (2.f * R * R);  // PDF at r = 2R
    for (int b = 1; b < 38; ++b) {
        const float r_center = 0.5f * (edges[b] + edges[b + 1]);
        if (r_center > 2.f * R) break;
        const float p_analytic = r_center / (2.f * R * R);
        const float p_measured = pdf[b];
        DOCTEST_CHECK(std::fabs(p_measured - p_analytic) < 0.06f * peak_analytic);
    }

    // Silhouette area for a unit sphere ≈ π R^2.
    const float sil = scm.getSilhouetteArea(701u);
    DOCTEST_CHECK(std::fabs(sil - float(M_PI) * R * R) < 0.02f);
}

DOCTEST_TEST_CASE("SimpleCanopyModel path-length distribution - spherical, oblique sun (rotation-invariant)") {
    Context context;
    PlantArchitecture pa(&context);
    SimpleCanopyModel scm(&context, &pa);
    scm.disableMessages();

    const float R = 1.0f;
    scm.setCrownEnvelope(makeBareEnvelope(702u, EnvelopeShape::ELLIPSOID,
                                           make_vec3(0.f, 0.f, 5.f),
                                           make_vec3(R, R, R), 0.f));

    // 60-degree-zenith sun. Sphere PDF is rotation invariant → still r/(2R^2).
    const float zen = float(60.0 * M_PI / 180.0);
    const vec3 s_dir = make_vec3(std::sin(zen), 0.f, std::cos(zen));
    scm.computePathLengthDistributions(s_dir, 200000, 40);

    std::vector<float> pdf = scm.getPathLengthPDF(702u);
    std::vector<float> edges = scm.getPathLengthBinEdges(702u);
    const float peak_analytic = 2.f * R / (2.f * R * R);
    for (int b = 1; b < 38; ++b) {
        const float r_center = 0.5f * (edges[b] + edges[b + 1]);
        if (r_center > 2.f * R) break;
        const float p_analytic = r_center / (2.f * R * R);
        DOCTEST_CHECK(std::fabs(pdf[b] - p_analytic) < 0.06f * peak_analytic);
    }
}

DOCTEST_TEST_CASE("SimpleCanopyModel path-length distribution - unit cube, vertical sun") {
    Context context;
    PlantArchitecture pa(&context);
    SimpleCanopyModel scm(&context, &pa);
    scm.disableMessages();

    const float H_half = 0.5f;  // cube of edge 1 m
    scm.setCrownEnvelope(makeBareEnvelope(703u, EnvelopeShape::RECT_PRISM,
                                           make_vec3(0.f, 0.f, 5.f),
                                           make_vec3(H_half, H_half, H_half), 0.f));

    scm.computePathLengthDistributions(make_vec3(0.f, 0.f, 1.f),
                                       /*N_rays=*/50000, /*N_bins=*/40);

    std::vector<float> pdf = scm.getPathLengthPDF(703u);
    std::vector<float> edges = scm.getPathLengthBinEdges(703u);
    // Every ray's chord should be exactly 1.0 m → all weight in the bin containing r=1.
    const float r_target = 2.f * H_half;
    int target_bin = -1;
    for (int b = 0; b < (int) pdf.size(); ++b) {
        if (edges[b] <= r_target && r_target < edges[b + 1]) {
            target_bin = b;
            break;
        }
    }
    DOCTEST_REQUIRE(target_bin >= 0);
    const float bin_width = edges[1] - edges[0];
    // PDF in target bin should be ~1/bin_width (delta convolved with bin); other bins ~0.
    DOCTEST_CHECK(pdf[target_bin] > 0.9f / bin_width);
    int nonzero_bins = 0;
    for (float p : pdf) if (p > 1e-3f) ++nonzero_bins;
    DOCTEST_CHECK(nonzero_bins <= 2);  // at most 1, possibly 2 adjacent if rounding straddles.

    // Silhouette area: cube cross-section at vertical sun = 1 m^2.
    DOCTEST_CHECK(std::fabs(scm.getSilhouetteArea(703u) - 1.f) < 0.02f);
}

DOCTEST_TEST_CASE("SimpleCanopyModel path-length distribution - unit cube, 45-degree sun in xz") {
    // For a unit cube traversed by a parallel ray field at 45° in xz, the chord length
    // through the cube is a tent function of lateral silhouette position v:
    //   chord(v) = L*sqrt(2) - 2|v|  on v in [-L*sqrt(2)/2, L*sqrt(2)/2].
    // |d chord / dv| = 2, two v map to each chord, so the chord PDF is UNIFORM on
    // [0, L*sqrt(2)] with height 1 / (L*sqrt(2)).
    Context context;
    PlantArchitecture pa(&context);
    SimpleCanopyModel scm(&context, &pa);
    scm.disableMessages();

    const float L = 1.f;            // edge length
    const float L_half = 0.5f * L;
    scm.setCrownEnvelope(makeBareEnvelope(704u, EnvelopeShape::RECT_PRISM,
                                           make_vec3(0.f, 0.f, 5.f),
                                           make_vec3(L_half, L_half, L_half), 0.f));

    const float a = std::sqrt(0.5f);  // sqrt(0.5) ≈ cos(45°)
    scm.computePathLengthDistributions(make_vec3(a, 0.f, a),
                                       /*N_rays=*/200000, /*N_bins=*/40);

    std::vector<float> pdf = scm.getPathLengthPDF(704u);
    std::vector<float> edges = scm.getPathLengthBinEdges(704u);
    const float r_max = L * std::sqrt(2.f);  // upper endpoint of uniform interval
    const float p_uniform = 1.f / r_max;     // 1 / (L*sqrt(2))

    // Interior bins (well inside (0, r_max)) should all sit near p_uniform.
    int interior_bins = 0;
    float worst_err = 0.f;
    for (int b = 0; b < (int) pdf.size(); ++b) {
        const float c = 0.5f * (edges[b] + edges[b + 1]);
        if (c > 0.1f * r_max && c < 0.9f * r_max) {
            ++interior_bins;
            worst_err = std::max(worst_err, std::fabs(pdf[b] - p_uniform));
        }
    }
    DOCTEST_REQUIRE(interior_bins > 4);
    DOCTEST_CHECK(worst_err < 0.10f * p_uniform);

    // Bins beyond r_max should be near zero.
    for (int b = 0; b < (int) pdf.size(); ++b) {
        const float c = 0.5f * (edges[b] + edges[b + 1]);
        if (c > r_max * 1.05f) {
            DOCTEST_CHECK(pdf[b] < 0.05f * p_uniform);
        }
    }

    // Silhouette area: rectangle L (along world +y) × L*sqrt(2) (perpendicular to ŝ in xz) = L^2*sqrt(2).
    const float sil = scm.getSilhouetteArea(704u);
    DOCTEST_CHECK(std::fabs(sil - L * L * std::sqrt(2.f)) < 0.02f);
}

namespace {

// Analytic single-crown leaf-intersection probability for a uniform-LAD sphere
// of radius R with a parallel-beam ray field:
//   p_D(r) = r / (2 R^2)  on  [0, 2R]
//   P_l = ∫_0^{2R} p_D(r) [1 − exp(−c r)] dr
//       = 1 − (1 − exp(−2 R c)) / (2 R^2 c^2)  +  exp(−2 R c) / (R c)
double analyticPlSphere(double R, double c) {
    if (c <= 0.0) return 0.0;
    const double x = 2.0 * R * c;
    const double e = std::exp(-x);
    return 1.0 - (1.0 - e) / (2.0 * R * R * c * c) + e / (R * c);
}

// Leaf-area-weighted analytic sunlit-fraction for a uniform-LAD sphere with parallel rays.
// See the sunlit fraction in doc/SimpleCanopyModel.dox (Section SCResults) for derivation:
//   f_sun = P_l / (c · <r>), where <r> = 4R/3 for sphere chords.
//         = 3 · P_l_sphere / (4 R c)
// NOTE: This is the leaf-area weighting (literal "fraction of leaves that are sunlit"),
// NOT Bailey 2025 AFM Eq. 10 which uses chord-probability weighting and gives a slightly
// different answer (~4 % off for R c = 0.5).
double analyticFsunSphereLeafWeighted(double R, double c) {
    if (c <= 0.0) return 1.0;
    return 3.0 * analyticPlSphere(R, c) / (4.0 * R * c);
}

}  // namespace

DOCTEST_TEST_CASE("SimpleCanopyModel direct-beam absorption - spherical crown matches analytic") {
    Context context;
    PlantArchitecture pa(&context);
    SimpleCanopyModel scm(&context, &pa);
    scm.disableMessages();

    const float R = 1.0f;
    const float G_const = 0.5f;          // spherical leaf-angle distribution
    const float a = 1.5f;                // m² m⁻³ → LAI = a·(4/3)R = 2.0 over πR²
    const float leaf_area_total = a * (4.f / 3.f) * float(M_PI) * R * R * R;  // ≈ 6.283 m²

    CrownEnvelope env;
    env.plantID = 801u;
    env.center = make_vec3(0.f, 0.f, 5.f);
    env.half_extents = make_vec3(R, R, R);
    env.rotation_phi = 0.f;
    env.shape = EnvelopeShape::ELLIPSOID;
    env.leaf_area_total = leaf_area_total;
    env.leaf_area_density = a;
    env.G_zenith = G_const;
    env.leaf_angle_distribution = LeafAngleDistribution::SPHERICAL;
    env.valid = true;
    scm.setCrownEnvelope(env);

    // Vertical sun, 200k rays for tight P_l accuracy.
    const vec3 sun = make_vec3(0.f, 0.f, 1.f);
    scm.computePathLengthDistributions(sun, /*N_rays=*/200000, /*N_bins=*/80);

    scm.setBand("PAR", 0.f, 0.f, 0.f);  // black leaves and soil
    const float Q0_direct = 1000.f;       // W m⁻²
    scm.run("PAR", sun, Q0_direct, /*Q0_diffuse=*/0.f);

    CrownResult res = scm.getCrownResult(801u);
    DOCTEST_CHECK(res.plantID == 801u);
    DOCTEST_CHECK(std::fabs(res.G - G_const) < 1e-4f);
    // Silhouette at vertical sun ≈ π R^2.
    DOCTEST_CHECK(std::fabs(res.silhouette_area - float(M_PI) * R * R) < 0.02f);
    DOCTEST_CHECK(std::fabs(res.ground_footprint - float(M_PI) * R * R) < 1e-5f);
    // LAI = total leaf area / πR² = (4/3)Ra ≈ 2.0 for our values.
    DOCTEST_CHECK(std::fabs(res.LAI - (4.f / 3.f) * R * a) < 0.01f);

    // P_l analytic at c = G·a = 0.75:
    const double P_l_analytic = analyticPlSphere(R, double(G_const) * double(a));
    DOCTEST_CHECK(std::fabs(double(res.P_l) - P_l_analytic) < 0.03 * P_l_analytic);

    // Q_abs_crown = Q0_direct · S(θ) · P_l   (Q0_direct is perpendicular-to-sun flux)
    const float Q_abs_analytic = Q0_direct * float(M_PI) * R * R * float(P_l_analytic);
    DOCTEST_CHECK(std::fabs(res.Q_abs_crown - Q_abs_analytic) < 0.04f * Q_abs_analytic);

    // Per-ground-area canopy absorption equals Q_abs_crown / πR² for a single crown
    // (since default A_ground = sum of ground footprints).
    const float Q_per_ground = scm.getCanopyAbsorbedPerGroundArea();
    DOCTEST_CHECK(std::fabs(Q_per_ground - res.Q_abs_crown / res.ground_footprint) < 1e-3f);
}

DOCTEST_TEST_CASE("SimpleCanopyModel direct-beam absorption - oblique sun (regression: no extra cos factor)") {
    // For an isolated sphere with spherical leaf-angle distribution, the silhouette
    // S(θ_s) = πR² is INVARIANT in the sun zenith angle, and G is constant 0.5 at
    // all directions, so P_l is also invariant. Therefore Q_abs_direct should be
    // the same at any θ_s when Q0_direct is the perpendicular-to-sun flux above
    // the canopy. A 30 deg sun must give the same Q_abs as a vertical sun within MC noise.
    //
    // This is a regression test: an earlier implementation had a spurious cos(θ_s)
    // factor in the direct-beam formula (caught by an external 3D-MC validation
    // run, masked by all earlier tests which used vertical sun where cos = 1).
    Context context;
    PlantArchitecture pa(&context);
    SimpleCanopyModel scm(&context, &pa);
    scm.disableMessages();

    const float R = 0.8f;
    const float G_const = 0.5f;
    const float a = 1.5f;
    const float leaf_area_total = a * (4.f / 3.f) * float(M_PI) * R * R * R;

    auto make_env = [&](uint id, vec3 center) {
        CrownEnvelope env;
        env.plantID = id;
        env.center = center;
        env.half_extents = make_vec3(R, R, R);
        env.rotation_phi = 0.f;
        env.shape = EnvelopeShape::ELLIPSOID;
        env.leaf_area_total = leaf_area_total;
        env.leaf_area_density = a;
        env.G_zenith = G_const;
        env.leaf_angle_distribution = LeafAngleDistribution::SPHERICAL;
        env.valid = true;
        return env;
    };

    const float Q0_direct = 1000.f;
    const double P_l_analytic = analyticPlSphere(R, double(G_const) * double(a));
    const float Q_abs_analytic = Q0_direct * float(M_PI) * R * R * float(P_l_analytic);

    // Run 1: vertical sun.
    {
        SimpleCanopyModel scm_vert(&context, &pa);
        scm_vert.disableMessages();
        scm_vert.setCrownEnvelope(make_env(601u, make_vec3(0.f, 0.f, 5.f)));
        const vec3 sun_vert = make_vec3(0.f, 0.f, 1.f);
        scm_vert.computePathLengthDistributions(sun_vert, 100000, 60);
        scm_vert.setBand("PAR", 0.f, 0.f, 0.f);
        scm_vert.run("PAR", sun_vert, Q0_direct, 0.f);
        const CrownResult r = scm_vert.getCrownResult(601u);
        DOCTEST_CHECK(std::fabs(r.Q_abs_direct - Q_abs_analytic) < 0.05f * Q_abs_analytic);
    }

    // Run 2: 30 deg zenith sun. Silhouette area for a sphere is invariant,
    // so Q_abs_direct must match the vertical-sun result and analytic prediction.
    {
        SimpleCanopyModel scm_obl(&context, &pa);
        scm_obl.disableMessages();
        scm_obl.setCrownEnvelope(make_env(602u, make_vec3(0.f, 0.f, 5.f)));
        const float theta = float(M_PI) / 6.f;  // 30 deg
        const vec3 sun_obl = make_vec3(std::sin(theta), 0.f, std::cos(theta));
        scm_obl.computePathLengthDistributions(sun_obl, 100000, 60);
        scm_obl.setBand("PAR", 0.f, 0.f, 0.f);
        scm_obl.run("PAR", sun_obl, Q0_direct, 0.f);
        const CrownResult r = scm_obl.getCrownResult(602u);
        // The buggy formula would give Q_abs = Q_abs_analytic · cos(30°) ≈ 0.866 · Q_abs_analytic.
        // 5 % tolerance keeps this well above MC noise but below the buggy ~14 % gap.
        DOCTEST_CHECK(std::fabs(r.Q_abs_direct - Q_abs_analytic) < 0.05f * Q_abs_analytic);
    }

    // Run 3: same geometry, 60 deg zenith sun. Buggy formula would give 0.5 × Q_abs_analytic.
    {
        SimpleCanopyModel scm_60(&context, &pa);
        scm_60.disableMessages();
        scm_60.setCrownEnvelope(make_env(603u, make_vec3(0.f, 0.f, 5.f)));
        const float theta = float(M_PI) / 3.f;  // 60 deg
        const vec3 sun_60 = make_vec3(std::sin(theta), 0.f, std::cos(theta));
        scm_60.computePathLengthDistributions(sun_60, 100000, 60);
        scm_60.setBand("PAR", 0.f, 0.f, 0.f);
        scm_60.run("PAR", sun_60, Q0_direct, 0.f);
        const CrownResult r = scm_60.getCrownResult(603u);
        DOCTEST_CHECK(std::fabs(r.Q_abs_direct - Q_abs_analytic) < 0.05f * Q_abs_analytic);
    }
}

DOCTEST_TEST_CASE("SimpleCanopyModel direct-beam absorption - two well-separated spheres scale linearly") {
    Context context;
    PlantArchitecture pa(&context);
    SimpleCanopyModel scm(&context, &pa);
    scm.disableMessages();

    const float R = 0.6f;
    const float G_const = 0.5f;
    const float a = 2.0f;

    auto make_sphere = [&](uint id, vec3 c) {
        CrownEnvelope e;
        e.plantID = id;
        e.center = c;
        e.half_extents = make_vec3(R, R, R);
        e.rotation_phi = 0.f;
        e.shape = EnvelopeShape::ELLIPSOID;
        e.leaf_area_total = a * (4.f / 3.f) * float(M_PI) * R * R * R;
        e.leaf_area_density = a;
        e.G_zenith = G_const;
        e.leaf_angle_distribution = LeafAngleDistribution::SPHERICAL;
        e.valid = true;
        return e;
    };

    scm.setCrownEnvelope(make_sphere(901u, make_vec3(0.f, 0.f, 3.f)));
    scm.setCrownEnvelope(make_sphere(902u, make_vec3(100.f, 0.f, 3.f)));  // far away

    const vec3 sun = make_vec3(0.f, 0.f, 1.f);
    scm.computePathLengthDistributions(sun, 50000, 60);
    scm.setBand("PAR", 0.f, 0.f, 0.f);
    scm.run("PAR", sun, /*Q0_direct=*/500.f);

    CrownResult r1 = scm.getCrownResult(901u);
    CrownResult r2 = scm.getCrownResult(902u);
    DOCTEST_REQUIRE(r1.Q_abs_crown > 0.f);
    DOCTEST_CHECK(std::fabs(r1.Q_abs_crown - r2.Q_abs_crown) < 0.05f * r1.Q_abs_crown);

    // Single-crown reference run for comparison.
    SimpleCanopyModel scm_single(&context, &pa);
    scm_single.disableMessages();
    scm_single.setCrownEnvelope(make_sphere(903u, make_vec3(0.f, 0.f, 3.f)));
    scm_single.computePathLengthDistributions(sun, 50000, 60);
    scm_single.setBand("PAR", 0.f, 0.f, 0.f);
    scm_single.run("PAR", sun, 500.f);
    CrownResult ref = scm_single.getCrownResult(903u);

    // Two crowns ≈ 2× single in canopy-wide aggregate.
    // Two crowns: A_ground = 2·πR² so Q_per_ground stays the same as single.
    const float Q_per_ground_two = scm.getCanopyAbsorbedPerGroundArea();
    const float Q_per_ground_one = scm_single.getCanopyAbsorbedPerGroundArea();
    DOCTEST_CHECK(std::fabs(Q_per_ground_two - Q_per_ground_one) < 0.05f * Q_per_ground_one);

    // Per-crown Q_abs matches single-crown reference within MC noise.
    DOCTEST_CHECK(std::fabs(r1.Q_abs_crown - ref.Q_abs_crown) < 0.05f * ref.Q_abs_crown);
}

DOCTEST_TEST_CASE("SimpleCanopyModel canopy-wide direct - linearity regression vs per-crown silhouette") {
    // Two well-separated spheres in CANOPY_WIDE mode should match PER_CROWN_SILHOUETTE
    // mode within Monte-Carlo noise. This is a regression test: the canopy-wide
    // launcher must reduce to the Phase 3 result when no two crowns share a ray.
    Context context;
    PlantArchitecture pa(&context);

    const float R = 0.6f;
    const float G_const = 0.5f;
    const float a = 2.0f;

    auto make_sphere = [&](uint id, vec3 c) {
        CrownEnvelope e;
        e.plantID = id;
        e.center = c;
        e.half_extents = make_vec3(R, R, R);
        e.rotation_phi = 0.f;
        e.shape = EnvelopeShape::ELLIPSOID;
        e.leaf_area_total = a * (4.f / 3.f) * float(M_PI) * R * R * R;
        e.leaf_area_density = a;
        e.G_zenith = G_const;
        e.leaf_angle_distribution = LeafAngleDistribution::SPHERICAL;
        e.valid = true;
        return e;
    };

    const vec3 sun = make_vec3(0.f, 0.f, 1.f);

    // Reference: PER_CROWN_SILHOUETTE on two well-separated spheres.
    SimpleCanopyModel scm_ref(&context, &pa);
    scm_ref.disableMessages();
    scm_ref.setCrownEnvelope(make_sphere(901u, make_vec3(0.f, 0.f, 3.f)));
    scm_ref.setCrownEnvelope(make_sphere(902u, make_vec3(100.f, 0.f, 3.f)));
    scm_ref.computePathLengthDistributions(sun, 50000, 60);
    scm_ref.setBand("PAR", 0.f, 0.f, 0.f);
    scm_ref.run("PAR", sun, /*Q0_direct=*/500.f);
    const CrownResult ref1 = scm_ref.getCrownResult(901u);
    const CrownResult ref2 = scm_ref.getCrownResult(902u);

    // CANOPY_WIDE on the same geometry. No path-length distributions needed.
    SimpleCanopyModel scm_cw(&context, &pa);
    scm_cw.disableMessages();
    scm_cw.setCrownEnvelope(make_sphere(901u, make_vec3(0.f, 0.f, 3.f)));
    scm_cw.setCrownEnvelope(make_sphere(902u, make_vec3(100.f, 0.f, 3.f)));
    scm_cw.setSamplingMode(SamplingMode::CANOPY_WIDE);
    scm_cw.setCanopyWideRays(200000);
    scm_cw.setBand("PAR", 0.f, 0.f, 0.f);
    scm_cw.run("PAR", sun, /*Q0_direct=*/500.f);
    const CrownResult cw1 = scm_cw.getCrownResult(901u);
    const CrownResult cw2 = scm_cw.getCrownResult(902u);

    // Mode reported back through getter is correct.
    DOCTEST_CHECK(scm_cw.getSamplingMode() == SamplingMode::CANOPY_WIDE);

    // Each crown's direct-beam result in CANOPY_WIDE mode should match the
    // PER_CROWN result within ~5 % MC noise. (Tighter tolerance would be
    // unreliable for 200k canopy-wide rays vs 50k per-crown rays.)
    DOCTEST_REQUIRE(ref1.Q_abs_direct > 0.f);
    DOCTEST_REQUIRE(cw1.Q_abs_direct > 0.f);
    DOCTEST_CHECK(std::fabs(cw1.Q_abs_direct - ref1.Q_abs_direct) < 0.05f * ref1.Q_abs_direct);
    DOCTEST_CHECK(std::fabs(cw2.Q_abs_direct - ref2.Q_abs_direct) < 0.05f * ref2.Q_abs_direct);

    // Silhouette areas should match too (≈ πR² for a sphere).
    const float pi_R2 = float(M_PI) * R * R;
    DOCTEST_CHECK(std::fabs(cw1.silhouette_area - pi_R2) < 0.05f * pi_R2);
    DOCTEST_CHECK(std::fabs(cw2.silhouette_area - pi_R2) < 0.05f * pi_R2);
}

DOCTEST_TEST_CASE("SimpleCanopyModel canopy-wide direct - linearity regression at oblique sun") {
    // Same as the vertical-sun linearity regression test, but with the sun at 30 deg
    // zenith. The canopy-wide sampling rectangle's (u, v) basis is non-trivial at
    // oblique sun (no longer aligned with world x/y), so this exercises the basis
    // construction and projection math. Two well-separated spheres should still
    // match the PER_CROWN_SILHOUETTE reference within MC noise.
    //
    // Regression test: a basis bug or any sun-angle-dependent error in the
    // canopy-wide launcher would break agreement at oblique sun.
    Context context;
    PlantArchitecture pa(&context);

    const float R = 0.6f;
    const float G_const = 0.5f;
    const float a = 2.0f;

    auto make_sphere = [&](uint id, vec3 c) {
        CrownEnvelope e;
        e.plantID = id;
        e.center = c;
        e.half_extents = make_vec3(R, R, R);
        e.rotation_phi = 0.f;
        e.shape = EnvelopeShape::ELLIPSOID;
        e.leaf_area_total = a * (4.f / 3.f) * float(M_PI) * R * R * R;
        e.leaf_area_density = a;
        e.G_zenith = G_const;
        e.leaf_angle_distribution = LeafAngleDistribution::SPHERICAL;
        e.valid = true;
        return e;
    };

    const float theta = float(M_PI) / 6.f;   // 30 deg
    const vec3 sun = make_vec3(std::sin(theta), 0.f, std::cos(theta));

    // PER_CROWN_SILHOUETTE reference.
    SimpleCanopyModel scm_ref(&context, &pa);
    scm_ref.disableMessages();
    scm_ref.setCrownEnvelope(make_sphere(951u, make_vec3(0.f, 0.f, 5.f)));
    scm_ref.setCrownEnvelope(make_sphere(952u, make_vec3(100.f, 0.f, 5.f)));
    scm_ref.computePathLengthDistributions(sun, 50000, 60);
    scm_ref.setBand("PAR", 0.f, 0.f, 0.f);
    scm_ref.run("PAR", sun, /*Q0_direct=*/500.f);
    const CrownResult ref1 = scm_ref.getCrownResult(951u);
    const CrownResult ref2 = scm_ref.getCrownResult(952u);

    // CANOPY_WIDE on the same geometry at the same oblique sun.
    SimpleCanopyModel scm_cw(&context, &pa);
    scm_cw.disableMessages();
    scm_cw.setCrownEnvelope(make_sphere(951u, make_vec3(0.f, 0.f, 5.f)));
    scm_cw.setCrownEnvelope(make_sphere(952u, make_vec3(100.f, 0.f, 5.f)));
    scm_cw.setSamplingMode(SamplingMode::CANOPY_WIDE);
    scm_cw.setCanopyWideRays(200000);
    scm_cw.setBand("PAR", 0.f, 0.f, 0.f);
    scm_cw.run("PAR", sun, /*Q0_direct=*/500.f);
    const CrownResult cw1 = scm_cw.getCrownResult(951u);
    const CrownResult cw2 = scm_cw.getCrownResult(952u);

    DOCTEST_REQUIRE(ref1.Q_abs_direct > 0.f);
    DOCTEST_REQUIRE(cw1.Q_abs_direct > 0.f);
    DOCTEST_CHECK(std::fabs(cw1.Q_abs_direct - ref1.Q_abs_direct) < 0.05f * ref1.Q_abs_direct);
    DOCTEST_CHECK(std::fabs(cw2.Q_abs_direct - ref2.Q_abs_direct) < 0.05f * ref2.Q_abs_direct);

    // For a sphere, silhouette area is sun-direction-invariant (= πR²).
    const float pi_R2 = float(M_PI) * R * R;
    DOCTEST_CHECK(std::fabs(cw1.silhouette_area - pi_R2) < 0.05f * pi_R2);
    DOCTEST_CHECK(std::fabs(cw2.silhouette_area - pi_R2) < 0.05f * pi_R2);
}

DOCTEST_TEST_CASE("SimpleCanopyModel canopy-wide direct - two stacked spheres shadow downstream crown") {
    // Two identical spheres concentric along the vertical sun axis. With the canopy-wide
    // launcher, every ray that hits the bottom sphere also passes through the top sphere
    // first, so the bottom sphere absorbs strictly less than the top sphere. The top
    // sphere should match the single-crown Phase 3 reference (nothing upstream of it).
    Context context;
    PlantArchitecture pa(&context);

    const float R = 0.6f;
    const float G_const = 0.5f;
    const float a = 2.0f;

    auto make_sphere = [&](uint id, vec3 c) {
        CrownEnvelope e;
        e.plantID = id;
        e.center = c;
        e.half_extents = make_vec3(R, R, R);
        e.rotation_phi = 0.f;
        e.shape = EnvelopeShape::ELLIPSOID;
        e.leaf_area_total = a * (4.f / 3.f) * float(M_PI) * R * R * R;
        e.leaf_area_density = a;
        e.G_zenith = G_const;
        e.leaf_angle_distribution = LeafAngleDistribution::SPHERICAL;
        e.valid = true;
        return e;
    };

    const vec3 sun = make_vec3(0.f, 0.f, 1.f);

    SimpleCanopyModel scm(&context, &pa);
    scm.disableMessages();
    // Top sphere centered at z=5, bottom at z=2 — separated by 3 m (5x sphere diameter) so
    // chord through each is independent, but both lie on the same vertical axis so they
    // share every ray through the central disk.
    scm.setCrownEnvelope(make_sphere(701u, make_vec3(0.f, 0.f, 5.f)));  // top
    scm.setCrownEnvelope(make_sphere(702u, make_vec3(0.f, 0.f, 2.f)));  // bottom
    scm.setSamplingMode(SamplingMode::CANOPY_WIDE);
    scm.setCanopyWideRays(300000);
    scm.setBand("PAR", 0.f, 0.f, 0.f);
    scm.run("PAR", sun, /*Q0_direct=*/500.f);

    const CrownResult top = scm.getCrownResult(701u);
    const CrownResult bot = scm.getCrownResult(702u);

    // Both crowns received direct flux.
    DOCTEST_REQUIRE(top.Q_abs_direct > 0.f);
    DOCTEST_REQUIRE(bot.Q_abs_direct > 0.f);

    // Shadowing: bottom sphere absorbs strictly less than top.
    DOCTEST_CHECK(bot.Q_abs_direct < top.Q_abs_direct);
    // ... and noticeably less. For c·R = 0.5·2·0.6 = 0.6 average optical depth
    // through the top sphere, upstream transmission averages ~0.55, so bottom
    // should be ~45 % attenuated — well outside MC noise (~3 % at 300k rays).
    DOCTEST_CHECK(bot.Q_abs_direct < 0.85f * top.Q_abs_direct);

    // Top sphere matches the single-crown Phase 3 reference (nothing shadows it).
    SimpleCanopyModel scm_single(&context, &pa);
    scm_single.disableMessages();
    scm_single.setCrownEnvelope(make_sphere(703u, make_vec3(0.f, 0.f, 5.f)));
    scm_single.computePathLengthDistributions(sun, 50000, 60);
    scm_single.setBand("PAR", 0.f, 0.f, 0.f);
    scm_single.run("PAR", sun, /*Q0_direct=*/500.f);
    const CrownResult ref = scm_single.getCrownResult(703u);
    DOCTEST_CHECK(std::fabs(top.Q_abs_direct - ref.Q_abs_direct) < 0.05f * ref.Q_abs_direct);

    // Energy-conservation regression: total canopy absorption in CANOPY_WIDE mode
    // must be ≤ what the per-crown isolated model would compute for the same two
    // crowns (shadowing only attenuates, never amplifies).
    SimpleCanopyModel scm_iso(&context, &pa);
    scm_iso.disableMessages();
    scm_iso.setCrownEnvelope(make_sphere(801u, make_vec3(0.f, 0.f, 5.f)));
    scm_iso.setCrownEnvelope(make_sphere(802u, make_vec3(0.f, 0.f, 2.f)));
    scm_iso.computePathLengthDistributions(sun, 50000, 60);
    scm_iso.setBand("PAR", 0.f, 0.f, 0.f);
    scm_iso.run("PAR", sun, /*Q0_direct=*/500.f);
    const float Q_total_cw = top.Q_abs_direct + bot.Q_abs_direct;
    const float Q_total_iso = scm_iso.getCrownResult(801u).Q_abs_direct
                              + scm_iso.getCrownResult(802u).Q_abs_direct;
    // Allow a small MC slop on the upper bound (Q_total_cw must not exceed
    // Q_total_iso by more than a few percent).
    DOCTEST_CHECK(Q_total_cw < 1.02f * Q_total_iso);
}

DOCTEST_TEST_CASE("SimpleCanopyModel canopy-wide diffuse - stacked spheres shadow downstream crown") {
    // Diffuse-only version of the stacked-spheres test. The two concentric spheres
    // share their vertical axis, so for *near-vertical* sky directions the top sphere
    // occludes the bottom; for sky directions further from vertical the spheres
    // separate in the projected plane and there's no shadowing. Net effect: bottom
    // sphere absorbs less diffuse than top, but the gap is smaller than in the
    // direct-vertical case because most of the hemisphere doesn't see the alignment.
    Context context;
    PlantArchitecture pa(&context);

    const float R = 0.6f;
    const float G_const = 0.5f;
    const float a = 2.0f;

    auto make_sphere = [&](uint id, vec3 c) {
        CrownEnvelope e;
        e.plantID = id;
        e.center = c;
        e.half_extents = make_vec3(R, R, R);
        e.rotation_phi = 0.f;
        e.shape = EnvelopeShape::ELLIPSOID;
        e.leaf_area_total = a * (4.f / 3.f) * float(M_PI) * R * R * R;
        e.leaf_area_density = a;
        e.G_zenith = G_const;
        e.leaf_angle_distribution = LeafAngleDistribution::SPHERICAL;
        e.valid = true;
        return e;
    };

    SimpleCanopyModel scm(&context, &pa);
    scm.disableMessages();
    scm.setCrownEnvelope(make_sphere(711u, make_vec3(0.f, 0.f, 5.f)));  // top
    scm.setCrownEnvelope(make_sphere(712u, make_vec3(0.f, 0.f, 2.f)));  // bottom
    scm.setSamplingMode(SamplingMode::CANOPY_WIDE);
    scm.setCanopyWideDiffuseRays(80000);
    scm.setBand("PAR", 0.f, 0.f, 0.f);
    // Vertical "sun" direction is required for the f_sun fallback machinery; the
    // direct branch is gated on Q0_direct > 0 so it stays inert here.
    const vec3 sun = make_vec3(0.f, 0.f, 1.f);
    scm.run("PAR", sun, /*Q0_direct=*/0.f, /*Q0_diffuse=*/1000.f);

    const CrownResult top = scm.getCrownResult(711u);
    const CrownResult bot = scm.getCrownResult(712u);

    // Both crowns absorbed nonzero diffuse flux.
    DOCTEST_REQUIRE(top.Q_abs_diffuse > 0.f);
    DOCTEST_REQUIRE(bot.Q_abs_diffuse > 0.f);

    // Direct branch was Q0_direct = 0, so Q_abs_direct should be 0 and
    // Q_abs_crown = Q_abs_diffuse.
    DOCTEST_CHECK(top.Q_abs_direct == 0.f);
    DOCTEST_CHECK(bot.Q_abs_direct == 0.f);
    DOCTEST_CHECK(std::fabs(top.Q_abs_crown - top.Q_abs_diffuse) < 1e-3f * top.Q_abs_diffuse);

    // Shadowing: bottom sphere absorbs less than top. The gap is much smaller than
    // for direct-vertical (only ~1-2 %) because the spheres are aligned along z
    // but the diffuse hemisphere covers all directions; only the near-vertical
    // sky-direction rings shadow the bottom. A 7×8 quadrature has just one ring
    // (θ≈6.4°, ~5 % of hemisphere weight) with full silhouette overlap, plus
    // ring 1 (θ≈19.3°, ~15 % of weight × 9 % overlap fraction). Net expected
    // reduction is on the order of 1-2 %; we require >0.5 % to keep the test
    // robust to MC noise (~0.1 % at 80k rays).
    DOCTEST_CHECK(bot.Q_abs_diffuse < top.Q_abs_diffuse);
    DOCTEST_CHECK(bot.Q_abs_diffuse < 0.995f * top.Q_abs_diffuse);

    // Top sphere absorbs the same diffuse flux as an isolated single-sphere reference
    // (the bottom sphere is below it from every sky direction with positive z, so
    // nothing shadows the top from above).
    SimpleCanopyModel scm_single(&context, &pa);
    scm_single.disableMessages();
    scm_single.setCrownEnvelope(make_sphere(713u, make_vec3(0.f, 0.f, 5.f)));
    scm_single.setSamplingMode(SamplingMode::CANOPY_WIDE);
    scm_single.setCanopyWideDiffuseRays(80000);
    scm_single.setBand("PAR", 0.f, 0.f, 0.f);
    scm_single.run("PAR", sun, /*Q0_direct=*/0.f, /*Q0_diffuse=*/1000.f);
    const CrownResult ref = scm_single.getCrownResult(713u);
    DOCTEST_CHECK(std::fabs(top.Q_abs_diffuse - ref.Q_abs_diffuse) < 0.05f * ref.Q_abs_diffuse);
}

DOCTEST_TEST_CASE("SimpleCanopyModel canopy-wide f_sun - stacked spheres bottom is more shaded") {
    // Phase 5f: per-ray f_sun accumulator under canopy-wide mode. Vertical sun through
    // two stacked spheres on the same axis. The top sphere sees no upstream attenuation
    // and its f_sun should match the leaf-area-weighted single-sphere analytic
    // f_sun = 3·P_l_sphere/(4Rc). The bottom sphere has exp(-c·chord_top) attenuation
    // on every ray that hits it, so f_sun_bottom < f_sun_top strictly.
    Context context;
    PlantArchitecture pa(&context);

    const float R = 0.6f;
    const float G_const = 0.5f;
    const float a = 2.0f;
    const float c = G_const * a;  // = 1.0

    auto make_sphere = [&](uint id, vec3 ctr) {
        CrownEnvelope e;
        e.plantID = id;
        e.center = ctr;
        e.half_extents = make_vec3(R, R, R);
        e.rotation_phi = 0.f;
        e.shape = EnvelopeShape::ELLIPSOID;
        e.leaf_area_total = a * (4.f / 3.f) * float(M_PI) * R * R * R;
        e.leaf_area_density = a;
        e.G_zenith = G_const;
        e.leaf_angle_distribution = LeafAngleDistribution::SPHERICAL;
        e.valid = true;
        return e;
    };

    SimpleCanopyModel scm(&context, &pa);
    scm.disableMessages();
    scm.setCrownEnvelope(make_sphere(721u, make_vec3(0.f, 0.f, 5.f)));  // top
    scm.setCrownEnvelope(make_sphere(722u, make_vec3(0.f, 0.f, 2.f)));  // bottom
    scm.setSamplingMode(SamplingMode::CANOPY_WIDE);
    scm.setCanopyWideRays(300000);
    scm.setBand("PAR", 0.f, 0.f, 0.f);
    const vec3 sun = make_vec3(0.f, 0.f, 1.f);
    scm.run("PAR", sun, /*Q0_direct=*/500.f, /*Q0_diffuse=*/0.f);

    const CrownResult top = scm.getCrownResult(721u);
    const CrownResult bot = scm.getCrownResult(722u);

    // Sanity: both f_sun in (0, 1) and partition complete.
    DOCTEST_CHECK(top.f_sun > 0.f);
    DOCTEST_CHECK(top.f_sun < 1.f);
    DOCTEST_CHECK(bot.f_sun > 0.f);
    DOCTEST_CHECK(bot.f_sun < 1.f);
    DOCTEST_CHECK(std::fabs(top.f_sun + top.f_shade - 1.0f) < 1e-5f);
    DOCTEST_CHECK(std::fabs(bot.f_sun + bot.f_shade - 1.0f) < 1e-5f);

    // Top sphere matches the leaf-area-weighted single-sphere analytic.
    const double f_sun_top_analytic = analyticFsunSphereLeafWeighted(R, c);
    DOCTEST_CHECK(std::fabs(double(top.f_sun) - f_sun_top_analytic)
                  < 0.03 * f_sun_top_analytic);

    // Bottom sphere is shadowed: f_sun strictly less than top.
    DOCTEST_CHECK(bot.f_sun < top.f_sun);
    // The attenuation factor along the central axis is exp(-c·2R) = exp(-1.2) ≈ 0.30,
    // averaged with grazing-ray contributions of order 1. The bottom f_sun should be
    // noticeably lower than the top (we require >20 % drop).
    DOCTEST_CHECK(bot.f_sun < 0.80f * top.f_sun);
}

DOCTEST_TEST_CASE("SimpleCanopyModel periodic BC - missing footprint throws") {
    Context context;
    PlantArchitecture pa(&context);
    SimpleCanopyModel scm(&context, &pa);
    scm.disableMessages();

    CrownEnvelope env;
    env.plantID = 1701u;
    env.center = make_vec3(0.f, 0.f, 1.f);
    env.half_extents = make_vec3(0.3f, 0.3f, 0.3f);
    env.shape = EnvelopeShape::ELLIPSOID;
    env.leaf_area_total = 0.5f;
    env.leaf_area_density = 2.f;
    env.G_zenith = 0.5f;
    env.leaf_angle_distribution = LeafAngleDistribution::SPHERICAL;
    env.valid = true;
    scm.setCrownEnvelope(env);

    scm.setSamplingMode(SamplingMode::CANOPY_WIDE);
    scm.setLateralBC(LateralBC::PERIODIC);
    scm.setBand("PAR", 0.f, 0.f, 0.f);
    DOCTEST_CHECK(scm.getLateralBC() == LateralBC::PERIODIC);

    // run() must throw because no canopy footprint was set.
    const vec3 sun = make_vec3(0.f, 0.f, 1.f);
    DOCTEST_CHECK_THROWS(scm.run("PAR", sun, 500.f, 0.f));

    // After supplying a footprint, run() succeeds.
    scm.setCanopyFootprint(2.f, 2.f);
    DOCTEST_CHECK_NOTHROW(scm.run("PAR", sun, 500.f, 0.f));
    float Lx_back = 0.f, Ly_back = 0.f;
    const vec2 c_back = scm.getCanopyFootprint(Lx_back, Ly_back);
    DOCTEST_CHECK(std::fabs(Lx_back - 2.f) < 1e-6f);
    DOCTEST_CHECK(std::fabs(Ly_back - 2.f) < 1e-6f);
    DOCTEST_CHECK(std::fabs(c_back.x) < 1e-6f);
    DOCTEST_CHECK(std::fabs(c_back.y) < 1e-6f);
}

DOCTEST_TEST_CASE("SimpleCanopyModel periodic BC - footprint with no ghost overlap matches DISCARD") {
    // With a footprint a few crown diameters wide at vertical sun, the ghost
    // envelopes sit laterally beside the central crown and are unreachable by
    // any ray (which travels straight down). PERIODIC should match DISCARD
    // within MC noise. Verifies that the periodic plumbing reduces to the
    // non-periodic case when ghosts don't overlap any ray paths.
    Context context;
    PlantArchitecture pa(&context);

    const float R = 0.5f;
    const float G_const = 0.5f;
    const float a = 1.5f;

    auto make_env = [&](uint id) {
        CrownEnvelope env;
        env.plantID = id;
        env.center = make_vec3(0.f, 0.f, 3.f);
        env.half_extents = make_vec3(R, R, R);
        env.shape = EnvelopeShape::ELLIPSOID;
        env.leaf_area_total = a * (4.f / 3.f) * float(M_PI) * R * R * R;
        env.leaf_area_density = a;
        env.G_zenith = G_const;
        env.leaf_angle_distribution = LeafAngleDistribution::SPHERICAL;
        env.valid = true;
        return env;
    };

    const vec3 sun = make_vec3(0.f, 0.f, 1.f);
    const float Q0_direct = 800.f;

    // DISCARD reference.
    SimpleCanopyModel scm_d(&context, &pa);
    scm_d.disableMessages();
    scm_d.setCrownEnvelope(make_env(1801u));
    scm_d.setSamplingMode(SamplingMode::CANOPY_WIDE);
    scm_d.setLateralBC(LateralBC::DISCARD);
    scm_d.setBand("PAR", 0.f, 0.f, 0.f);
    scm_d.run("PAR", sun, Q0_direct, 0.f);
    const CrownResult r_d = scm_d.getCrownResult(1801u);

    // PERIODIC with footprint 5R × 5R (= 2.5 m). Ghosts sit at ±2.5 m laterally,
    // a vertical ray over the central crown never reaches them.
    SimpleCanopyModel scm_p(&context, &pa);
    scm_p.disableMessages();
    scm_p.setCrownEnvelope(make_env(1802u));
    scm_p.setSamplingMode(SamplingMode::CANOPY_WIDE);
    scm_p.setLateralBC(LateralBC::PERIODIC);
    scm_p.setCanopyFootprint(5.f * R, 5.f * R);
    scm_p.setBand("PAR", 0.f, 0.f, 0.f);
    scm_p.run("PAR", sun, Q0_direct, 0.f);
    const CrownResult r_p = scm_p.getCrownResult(1802u);

    DOCTEST_REQUIRE(r_d.Q_abs_direct > 0.f);
    DOCTEST_REQUIRE(r_p.Q_abs_direct > 0.f);
    DOCTEST_CHECK(std::fabs(r_p.Q_abs_direct - r_d.Q_abs_direct) < 0.05f * r_d.Q_abs_direct);
    DOCTEST_CHECK(std::fabs(r_p.f_sun - r_d.f_sun) < 0.04f);
}

DOCTEST_TEST_CASE("SimpleCanopyModel periodic BC - oblique sun shadows from ghost neighbors") {
    // Single crown in a tight periodic tile. At vertical sun, ghost copies are
    // directly to the sides and don't shadow the central crown (sun goes straight
    // down through gaps). At oblique sun, ghost copies upstream of the central
    // crown along the sun direction cast shadows over part of its silhouette.
    //
    // Test: f_sun and Q_abs_direct at oblique sun should be LOWER than at
    // vertical sun in the same periodic geometry (more shadowing at oblique).
    Context context;
    PlantArchitecture pa(&context);

    const float R = 0.4f;
    const float G_const = 0.5f;
    const float a = 2.0f;
    // Footprint just larger than the crown diameter (2R = 0.8). At vertical sun
    // the ghost copies are 0.85 m away and unreachable by rays in the sampling
    // rectangle (which spans only ±0.425 m in u,v). At 45° zenith the ghost
    // crowns project into the same sampling region as the central crown
    // (projected gap = 0.85·cos45° ≈ 0.601 m, less than 2R = 0.8 m), so the
    // upstream ghost casts a shadow over part of the central crown's silhouette.
    const float Lx = 0.85f;
    const float Ly = 0.85f;

    auto make_env = [&](uint id) {
        CrownEnvelope env;
        env.plantID = id;
        env.center = make_vec3(0.f, 0.f, 2.f);
        env.half_extents = make_vec3(R, R, R);
        env.shape = EnvelopeShape::ELLIPSOID;
        env.leaf_area_total = a * (4.f / 3.f) * float(M_PI) * R * R * R;
        env.leaf_area_density = a;
        env.G_zenith = G_const;
        env.leaf_angle_distribution = LeafAngleDistribution::SPHERICAL;
        env.valid = true;
        return env;
    };

    const float Q0_direct = 800.f;

    // Vertical sun reference.
    SimpleCanopyModel scm_v(&context, &pa);
    scm_v.disableMessages();
    scm_v.setCrownEnvelope(make_env(1901u));
    scm_v.setSamplingMode(SamplingMode::CANOPY_WIDE);
    scm_v.setLateralBC(LateralBC::PERIODIC);
    scm_v.setCanopyFootprint(Lx, Ly);
    scm_v.setBand("PAR", 0.f, 0.f, 0.f);
    scm_v.run("PAR", make_vec3(0.f, 0.f, 1.f), Q0_direct, 0.f);
    const CrownResult r_v = scm_v.getCrownResult(1901u);

    // 45-degree zenith sun, same footprint.
    SimpleCanopyModel scm_o(&context, &pa);
    scm_o.disableMessages();
    scm_o.setCrownEnvelope(make_env(1902u));
    scm_o.setSamplingMode(SamplingMode::CANOPY_WIDE);
    scm_o.setLateralBC(LateralBC::PERIODIC);
    scm_o.setCanopyFootprint(Lx, Ly);
    scm_o.setBand("PAR", 0.f, 0.f, 0.f);
    const float theta = float(M_PI) / 4.f;
    scm_o.run("PAR", make_vec3(std::sin(theta), 0.f, std::cos(theta)), Q0_direct, 0.f);
    const CrownResult r_o = scm_o.getCrownResult(1902u);

    DOCTEST_REQUIRE(r_v.Q_abs_direct > 0.f);
    DOCTEST_REQUIRE(r_o.Q_abs_direct > 0.f);

    // At oblique sun the ghost neighbor 1.2 m away in +x shadows part of the
    // central crown's silhouette; f_sun should drop noticeably from vertical.
    DOCTEST_CHECK(r_o.f_sun < r_v.f_sun);
    // Q_abs_direct is per-crown perpendicular-flux absorbed power. At oblique sun
    // the upstream ghosts attenuate the beam reaching the central crown so the
    // central crown's Q_abs_direct should also drop.
    DOCTEST_CHECK(r_o.Q_abs_direct < r_v.Q_abs_direct);

    // Energy conservation: Q_abs_direct must not exceed Q0_direct · S_max per tile,
    // where S_max ≈ πR² (no overlap from neighbors in projection). Loose upper bound.
    const float S_max = float(M_PI) * R * R;
    DOCTEST_CHECK(r_v.Q_abs_direct < 1.05f * Q0_direct * S_max);
    DOCTEST_CHECK(r_o.Q_abs_direct < 1.05f * Q0_direct * S_max);
}

namespace {

// Fraction of a crown's absorbed diffuse that run() assigned to its sunlit leaves,
// recovered from the per-population fluxes: the shaded population carries
// Q_abs_shaded · f_shade · A_leaf of the crown's Q_abs_diffuse, the sunlit one the rest.
float sunlitShareOfDiffuse(const CrownResult &res, float leaf_area_total) {
    const float Q_diff_shaded = res.Q_abs_shaded * res.f_shade * leaf_area_total;
    return 1.f - Q_diff_shaded / res.Q_abs_diffuse;
}

}  // namespace

DOCTEST_TEST_CASE("SimpleCanopyModel canopy-wide sunlit diffuse - crown under an opaque lid has no sunlit diffuse") {
    // A wide, nearly opaque lid crown sits above a sphere with the sun overhead. Every
    // sun-direction path out of the sphere crosses the lid with optical depth > 11, so
    // essentially none of the sphere's leaves are sunlit and none of its absorbed
    // diffuse can be on sunlit leaves. The sphere still absorbs diffuse arriving from
    // the side, under the lid.
    Context context;
    PlantArchitecture pa(&context);

    const float G_const = 0.5f;
    const vec3 lid_radii = make_vec3(1.5f, 1.5f, 0.3f);
    const float a_lid = 40.f;
    const float R = 0.5f;
    const float a_sphere = 2.f;

    CrownEnvelope lid;
    lid.plantID = 2001u;
    lid.center = make_vec3(0.f, 0.f, 3.f);
    lid.half_extents = lid_radii;
    lid.shape = EnvelopeShape::ELLIPSOID;
    lid.leaf_area_density = a_lid;
    lid.leaf_area_total = a_lid * (4.f / 3.f) * float(M_PI) * lid_radii.x * lid_radii.y * lid_radii.z;
    lid.G_zenith = G_const;
    lid.leaf_angle_distribution = LeafAngleDistribution::SPHERICAL;
    lid.valid = true;

    CrownEnvelope sphere;
    sphere.plantID = 2002u;
    sphere.center = make_vec3(0.f, 0.f, 1.5f);
    sphere.half_extents = make_vec3(R, R, R);
    sphere.shape = EnvelopeShape::ELLIPSOID;
    sphere.leaf_area_density = a_sphere;
    sphere.leaf_area_total = a_sphere * (4.f / 3.f) * float(M_PI) * R * R * R;
    sphere.G_zenith = G_const;
    sphere.leaf_angle_distribution = LeafAngleDistribution::SPHERICAL;
    sphere.valid = true;

    SimpleCanopyModel scm(&context, &pa);
    scm.disableMessages();
    scm.setCrownEnvelope(lid);
    scm.setCrownEnvelope(sphere);
    scm.setSamplingMode(SamplingMode::CANOPY_WIDE);
    scm.setBand("PAR", 0.f, 0.f, 0.f);
    scm.run("PAR", make_vec3(0.f, 0.f, 1.f), /*Q0_direct=*/800.f, /*Q0_diffuse=*/200.f);

    const CrownResult res = scm.getCrownResult(2002u);
    DOCTEST_REQUIRE(res.Q_abs_diffuse > 0.f);
    DOCTEST_CHECK(res.f_sun < 1e-3f);
    DOCTEST_CHECK(sunlitShareOfDiffuse(res, sphere.leaf_area_total) < 0.02f);
}

DOCTEST_TEST_CASE("SimpleCanopyModel canopy-wide sunlit diffuse - periodic neighbors shade the sun path") {
    // Periodic tiling of a dense rectangular lid (with narrow gaps between tiles) above
    // a sphere, sun at 60 degree zenith along +x. The sun-direction path out of the
    // central sphere leaves the central tile before reaching lid height, so it is the
    // lid copies in the neighboring tiles that shade it: every path crosses at least
    // ~0.48 m of lid (optical depth > 4.8). Almost none of the sphere's absorbed
    // diffuse can be on sunlit leaves.
    Context context;
    PlantArchitecture pa(&context);

    const float G_const = 0.5f;
    const float a_lid = 20.f;
    const float R = 0.3f;
    const float a_sphere = 2.f;
    const float L = 1.f;

    CrownEnvelope lid;
    lid.plantID = 2101u;
    lid.center = make_vec3(0.f, 0.f, 2.f);
    lid.half_extents = make_vec3(0.45f, 0.45f, 0.15f);
    lid.shape = EnvelopeShape::RECT_PRISM;
    lid.leaf_area_density = a_lid;
    lid.leaf_area_total = a_lid * 8.f * lid.half_extents.x * lid.half_extents.y * lid.half_extents.z;
    lid.G_zenith = G_const;
    lid.leaf_angle_distribution = LeafAngleDistribution::SPHERICAL;
    lid.valid = true;

    CrownEnvelope sphere;
    sphere.plantID = 2102u;
    sphere.center = make_vec3(0.f, 0.f, 1.f);
    sphere.half_extents = make_vec3(R, R, R);
    sphere.shape = EnvelopeShape::ELLIPSOID;
    sphere.leaf_area_density = a_sphere;
    sphere.leaf_area_total = a_sphere * (4.f / 3.f) * float(M_PI) * R * R * R;
    sphere.G_zenith = G_const;
    sphere.leaf_angle_distribution = LeafAngleDistribution::SPHERICAL;
    sphere.valid = true;

    SimpleCanopyModel scm(&context, &pa);
    scm.disableMessages();
    scm.setCrownEnvelope(lid);
    scm.setCrownEnvelope(sphere);
    scm.setSamplingMode(SamplingMode::CANOPY_WIDE);
    scm.setLateralBC(LateralBC::PERIODIC);
    scm.setCanopyFootprint(L, L);
    scm.setBand("PAR", 0.f, 0.f, 0.f);
    const float theta_s = float(M_PI) / 3.f;
    scm.run("PAR", make_vec3(std::sin(theta_s), 0.f, std::cos(theta_s)), /*Q0_direct=*/800.f, /*Q0_diffuse=*/200.f);

    const CrownResult res = scm.getCrownResult(2102u);
    DOCTEST_REQUIRE(res.Q_abs_diffuse > 0.f);
    DOCTEST_CHECK(res.f_sun < 0.02f);
    DOCTEST_CHECK(sunlitShareOfDiffuse(res, sphere.leaf_area_total) < 0.05f);
}

DOCTEST_TEST_CASE("SimpleCanopyModel direct-beam absorption - P_l monotone in LAD") {
    Context context;
    PlantArchitecture pa(&context);

    const float R = 1.0f;
    const float G_const = 0.5f;
    const vec3 sun = make_vec3(0.f, 0.f, 1.f);

    float prev_Pl = -1.f;
    for (float a : {0.5f, 1.f, 2.f, 4.f, 8.f}) {
        SimpleCanopyModel scm(&context, &pa);
        scm.disableMessages();
        CrownEnvelope env;
        env.plantID = 1001u;
        env.center = make_vec3(0.f, 0.f, 3.f);
        env.half_extents = make_vec3(R, R, R);
        env.shape = EnvelopeShape::ELLIPSOID;
        env.leaf_area_total = a * (4.f / 3.f) * float(M_PI) * R * R * R;
        env.leaf_area_density = a;
        env.G_zenith = G_const;
        env.leaf_angle_distribution = LeafAngleDistribution::SPHERICAL;
        env.valid = true;
        scm.setCrownEnvelope(env);

        scm.computePathLengthDistributions(sun, 50000, 60);
        scm.setBand("PAR", 0.f, 0.f, 0.f);
        scm.run("PAR", sun, 1000.f);

        const float Pl = scm.getCrownResult(1001u).P_l;
        DOCTEST_CHECK(Pl > prev_Pl);
        DOCTEST_CHECK(Pl < 1.0f);
        prev_Pl = Pl;
    }
    // The largest LAD (8) should be close to 1 (highly absorbing crown).
    DOCTEST_CHECK(prev_Pl > 0.95f);
}

DOCTEST_TEST_CASE("SimpleCanopyModel diffuse absorption - isotropic sky sphere matches 2*pi*R^2*Q0*P_l") {
    // For an isolated sphere of radius R under an isotropic sky (radiance L_d = Q0_diffuse / pi),
    // S(θ, φ) = π R^2 and P_l(θ, φ) = P_l are direction-independent, so the hemisphere integral
    // collapses to
    //   Q_abs_diffuse = ∫ L_d S(θ, φ) P_l sin(θ) dθ dφ
    //                 = L_d · π R^2 · P_l · ∫_0^{π/2} sin(θ) dθ · ∫_0^{2π} dφ
    //                 = (Q0_diffuse / π) · π R^2 · P_l · 1 · 2π = 2 π R^2 Q0_diffuse P_l.
    Context context;
    PlantArchitecture pa(&context);
    SimpleCanopyModel scm(&context, &pa);
    scm.disableMessages();

    const float R = 1.0f;
    const float G_const = 0.5f;
    const float a = 1.5f;

    CrownEnvelope env;
    env.plantID = 1201u;
    env.center = make_vec3(0.f, 0.f, 5.f);
    env.half_extents = make_vec3(R, R, R);
    env.shape = EnvelopeShape::ELLIPSOID;
    env.leaf_area_total = a * (4.f / 3.f) * float(M_PI) * R * R * R;
    env.leaf_area_density = a;
    env.G_zenith = G_const;
    env.leaf_angle_distribution = LeafAngleDistribution::SPHERICAL;
    env.valid = true;
    scm.setCrownEnvelope(env);

    // For pure diffuse (Q0_direct=0) the stored direct-beam path-length data isn't required by
    // run(), but compute it anyway so the silhouette_area and P_l fields are populated.
    const vec3 sun = make_vec3(0.f, 0.f, 1.f);
    scm.computePathLengthDistributions(sun, 50000, 60);

    scm.setBand("PAR", 0.f, 0.f, 0.f);
    scm.setDiffuseQuadrature(9, 8);     // 72 sky directions
    scm.setDiffuseRays(3000, 40);

    const float Q0_diffuse = 1000.f;
    scm.run("PAR", sun, /*Q0_direct=*/0.f, Q0_diffuse);

    CrownResult res = scm.getCrownResult(1201u);
    const double P_l_analytic = analyticPlSphere(R, double(G_const) * double(a));
    const float Q_abs_diffuse_analytic =
        2.f * float(M_PI) * R * R * Q0_diffuse * float(P_l_analytic);

    DOCTEST_CHECK(res.Q_abs_direct == 0.f);
    DOCTEST_CHECK(std::fabs(res.Q_abs_diffuse - Q_abs_diffuse_analytic)
                  < 0.05f * Q_abs_diffuse_analytic);
    // Q_abs_crown should equal direct + diffuse.
    DOCTEST_CHECK(std::fabs(res.Q_abs_crown - res.Q_abs_diffuse) < 1e-3f);
}

DOCTEST_TEST_CASE("SimpleCanopyModel absorption - direct + diffuse decompose and sum") {
    Context context;
    PlantArchitecture pa(&context);
    SimpleCanopyModel scm(&context, &pa);
    scm.disableMessages();

    const float R = 1.0f;
    const float G_const = 0.5f;
    const float a = 1.5f;

    CrownEnvelope env;
    env.plantID = 1301u;
    env.center = make_vec3(0.f, 0.f, 5.f);
    env.half_extents = make_vec3(R, R, R);
    env.shape = EnvelopeShape::ELLIPSOID;
    env.leaf_area_total = a * (4.f / 3.f) * float(M_PI) * R * R * R;
    env.leaf_area_density = a;
    env.G_zenith = G_const;
    env.leaf_angle_distribution = LeafAngleDistribution::SPHERICAL;
    env.valid = true;
    scm.setCrownEnvelope(env);

    const vec3 sun = make_vec3(0.f, 0.f, 1.f);
    scm.computePathLengthDistributions(sun, 50000, 60);

    scm.setBand("PAR", 0.f, 0.f, 0.f);
    scm.setDiffuseQuadrature(7, 8);
    scm.setDiffuseRays(2000, 40);

    const float Q0_direct = 800.f;
    const float Q0_diffuse = 200.f;
    scm.run("PAR", sun, Q0_direct, Q0_diffuse);

    CrownResult res = scm.getCrownResult(1301u);
    const double P_l_analytic = analyticPlSphere(R, double(G_const) * double(a));
    const float Q_abs_direct_analytic =
        Q0_direct * 1.f * float(M_PI) * R * R * float(P_l_analytic);
    const float Q_abs_diffuse_analytic =
        2.f * float(M_PI) * R * R * Q0_diffuse * float(P_l_analytic);

    DOCTEST_CHECK(std::fabs(res.Q_abs_direct - Q_abs_direct_analytic)
                  < 0.04f * Q_abs_direct_analytic);
    DOCTEST_CHECK(std::fabs(res.Q_abs_diffuse - Q_abs_diffuse_analytic)
                  < 0.06f * Q_abs_diffuse_analytic);
    DOCTEST_CHECK(std::fabs(res.Q_abs_crown - (res.Q_abs_direct + res.Q_abs_diffuse)) < 1e-3f);
}

DOCTEST_TEST_CASE("SimpleCanopyModel sunlit fraction - sphere matches leaf-area-weighted analytic") {
    Context context;
    PlantArchitecture pa(&context);
    SimpleCanopyModel scm(&context, &pa);
    scm.disableMessages();

    const float R = 1.0f;
    const float G_const = 0.5f;
    const float a = 1.5f;

    CrownEnvelope env;
    env.plantID = 1401u;
    env.center = make_vec3(0.f, 0.f, 5.f);
    env.half_extents = make_vec3(R, R, R);
    env.shape = EnvelopeShape::ELLIPSOID;
    env.leaf_area_total = a * (4.f / 3.f) * float(M_PI) * R * R * R;
    env.leaf_area_density = a;
    env.G_zenith = G_const;
    env.leaf_angle_distribution = LeafAngleDistribution::SPHERICAL;
    env.valid = true;
    scm.setCrownEnvelope(env);

    const vec3 sun = make_vec3(0.f, 0.f, 1.f);
    scm.computePathLengthDistributions(sun, 200000, 80);
    scm.setBand("PAR", 0.f, 0.f, 0.f);
    scm.run("PAR", sun, /*Q0_direct=*/1000.f, /*Q0_diffuse=*/0.f);

    CrownResult res = scm.getCrownResult(1401u);
    // Leaf-area-weighted analytic: f_sun = 3·P_l_sphere/(4Rc).
    // See the sunlit fraction in doc/SimpleCanopyModel.dox (Section SCResults).
    const double f_sun_analytic = analyticFsunSphereLeafWeighted(R, double(G_const) * double(a));
    DOCTEST_CHECK(std::fabs(double(res.f_sun) - f_sun_analytic) < 0.03 * f_sun_analytic);
    DOCTEST_CHECK(std::fabs(res.f_sun + res.f_shade - 1.0f) < 1e-5f);

    // Alternate definition gives a slightly different (but well-defined) value for a sphere.
    const float f_sun_alt = scm.getCrownSunlitFraction_alt(1401u);
    DOCTEST_CHECK(f_sun_alt > 0.f);
    DOCTEST_CHECK(f_sun_alt < 1.f);
    // Alternate is closely related but not identical to path-length for a sphere.
    DOCTEST_CHECK(std::fabs(f_sun_alt - res.f_sun) < 0.10f * res.f_sun);
}

DOCTEST_TEST_CASE("SimpleCanopyModel sunlit fraction - sphere f_sun is sun-angle invariant") {
    // For a uniform-LAD sphere with a spherical leaf-angle distribution, both the
    // chord PDF p_D(r) = r/(2R²) and G = 0.5 are invariant in θ_s, so
    // f_sun = P_l / (c · <r>) must also be invariant. Run at zenith = 0, 30, 60 deg
    // and check all three match the leaf-area-weighted analytic 3·P_l_sphere/(4Rc).
    //
    // Regression test: catches any spurious cos(θ_s) factor that could sneak into
    // the f_sun chain (kernel, finalization block, or back-derivation from the
    // canopy-wide accumulators).
    Context context;
    PlantArchitecture pa(&context);

    const float R = 1.0f;
    const float G_const = 0.5f;
    const float a = 1.5f;
    const float leaf_area_total = a * (4.f / 3.f) * float(M_PI) * R * R * R;
    const double f_sun_analytic = analyticFsunSphereLeafWeighted(R, double(G_const) * double(a));

    auto make_env = [&](uint id) {
        CrownEnvelope env;
        env.plantID = id;
        env.center = make_vec3(0.f, 0.f, 5.f);
        env.half_extents = make_vec3(R, R, R);
        env.shape = EnvelopeShape::ELLIPSOID;
        env.leaf_area_total = leaf_area_total;
        env.leaf_area_density = a;
        env.G_zenith = G_const;
        env.leaf_angle_distribution = LeafAngleDistribution::SPHERICAL;
        env.valid = true;
        return env;
    };

    const float zenith_deg_list[3] = {0.f, 30.f, 60.f};
    for (int j = 0; j < 3; ++j) {
        const float theta = float(M_PI) * zenith_deg_list[j] / 180.f;
        const vec3 sun = make_vec3(std::sin(theta), 0.f, std::cos(theta));

        SimpleCanopyModel scm(&context, &pa);
        scm.disableMessages();
        scm.setCrownEnvelope(make_env(uint(1601u + j)));
        scm.computePathLengthDistributions(sun, 100000, 80);
        scm.setBand("PAR", 0.f, 0.f, 0.f);
        scm.run("PAR", sun, 1000.f, 0.f);
        CrownResult res = scm.getCrownResult(uint(1601u + j));

        // f_sun must match the analytic and be invariant across angles within MC noise.
        DOCTEST_CHECK(std::fabs(double(res.f_sun) - f_sun_analytic) < 0.04 * f_sun_analytic);
        DOCTEST_CHECK(std::fabs(res.f_sun + res.f_shade - 1.f) < 1e-5f);
    }
}

DOCTEST_TEST_CASE("SimpleCanopyModel sunlit fraction - homogeneous-canopy limit (tall prism)") {
    // For a path-length distribution concentrated at r = H (delta), the path-length
    // integral collapses to f_sun = (1 − exp(−G·a·H))/(G·a·H) which is Bailey 2025
    // Eq. 3 with LAI = a·H and vertical sun (cos θ_s = 1). A flat, wide rect prism
    // with vertical sun produces this limit: every chord through the prism = H.
    Context context;
    PlantArchitecture pa(&context);
    SimpleCanopyModel scm(&context, &pa);
    scm.disableMessages();

    const float H = 2.0f;            // prism height
    const float w = 5.0f;            // prism half-width (huge so silhouette dominates)
    const float a = 1.0f;
    const float G_const = 0.5f;

    CrownEnvelope env;
    env.plantID = 1501u;
    env.center = make_vec3(0.f, 0.f, H);
    env.half_extents = make_vec3(w, w, 0.5f * H);
    env.shape = EnvelopeShape::RECT_PRISM;
    env.leaf_area_total = a * (2.f * w) * (2.f * w) * H;
    env.leaf_area_density = a;
    env.G_zenith = G_const;
    env.leaf_angle_distribution = LeafAngleDistribution::SPHERICAL;
    env.valid = true;
    scm.setCrownEnvelope(env);

    const vec3 sun = make_vec3(0.f, 0.f, 1.f);
    scm.computePathLengthDistributions(sun, 50000, 60);
    scm.setBand("PAR", 0.f, 0.f, 0.f);
    scm.run("PAR", sun, 1000.f, 0.f);

    CrownResult res = scm.getCrownResult(1501u);
    const float GaH = G_const * a * H;
    const float f_sun_homog = (1.f - std::exp(-GaH)) / GaH;
    DOCTEST_CHECK(std::fabs(res.f_sun - f_sun_homog) < 0.03f * f_sun_homog);

    // Alternate Eq. 11 should agree with the path-length form in the homogeneous limit.
    const float f_sun_alt = scm.getCrownSunlitFraction_alt(1501u);
    DOCTEST_CHECK(std::fabs(f_sun_alt - res.f_sun) < 0.03f * res.f_sun);
}

DOCTEST_TEST_CASE("SimpleCanopyModel sunlit fraction - homogeneous canopy at oblique sun") {
    // For a wide flat prism of vertical thickness H, the chord through the slab at
    // sun zenith θ is H/cos(θ) (away from the side edges). The homogeneous-limit
    // f_sun analytic becomes
    //   f_sun(θ) = (1 − exp(−c·H/cos θ)) / (c·H/cos θ)
    // which is the same expression as the vertical-sun case but with effective
    // chord H/cos θ. Tests the f_sun kernel and path-length sampler at θ=30 deg.
    //
    // Regression test: a cos bug in either the kernel or the silhouette / chord
    // calculation would break the agreement at non-vertical sun.
    Context context;
    PlantArchitecture pa(&context);
    SimpleCanopyModel scm(&context, &pa);
    scm.disableMessages();

    const float H = 2.0f;            // prism vertical thickness
    const float w = 20.0f;           // half-width — very wide so edge effects are small at θ=30°
    const float a = 1.0f;
    const float G_const = 0.5f;

    CrownEnvelope env;
    env.plantID = 1551u;
    env.center = make_vec3(0.f, 0.f, H);
    env.half_extents = make_vec3(w, w, 0.5f * H);
    env.shape = EnvelopeShape::RECT_PRISM;
    env.leaf_area_total = a * (2.f * w) * (2.f * w) * H;
    env.leaf_area_density = a;
    env.G_zenith = G_const;
    env.leaf_angle_distribution = LeafAngleDistribution::SPHERICAL;
    env.valid = true;
    scm.setCrownEnvelope(env);

    const float theta = float(M_PI) / 6.f;   // 30 deg zenith
    const vec3 sun = make_vec3(std::sin(theta), 0.f, std::cos(theta));
    scm.computePathLengthDistributions(sun, 80000, 60);
    scm.setBand("PAR", 0.f, 0.f, 0.f);
    scm.run("PAR", sun, 1000.f, 0.f);

    CrownResult res = scm.getCrownResult(1551u);

    // Effective chord through the slab at oblique sun.
    const float chord = H / std::cos(theta);
    const float c = G_const * a;
    const float f_sun_homog_oblique = (1.f - std::exp(-c * chord)) / (c * chord);

    // Edge-effect tolerance: at θ=30° on a half-width-20m prism with H=2m, rays
    // entering within H·tan(30°) = 1.155m of the side have shorter chords; that's
    // ~5.8 % of rays from each of two affected edges. 8 % tolerance covers it.
    DOCTEST_CHECK(std::fabs(res.f_sun - f_sun_homog_oblique) < 0.08f * f_sun_homog_oblique);

    // Sanity: f_sun at oblique sun is LOWER than at vertical sun for the same
    // canopy (longer chord → more leaves per chord → smaller sunlit fraction).
    const float f_sun_vertical = (1.f - std::exp(-c * H)) / (c * H);
    DOCTEST_CHECK(res.f_sun < f_sun_vertical);
}

DOCTEST_TEST_CASE("SimpleCanopyModel sunlit fraction - per-leaf flux conservation") {
    // Energy conservation per unit leaf area:
    //   Q_abs_sunlit · f_sun · LA + Q_abs_shaded · (1 − f_sun) · LA = Q_abs_direct + Q_abs_diffuse
    Context context;
    PlantArchitecture pa(&context);
    SimpleCanopyModel scm(&context, &pa);
    scm.disableMessages();

    const float R = 1.0f;
    const float a = 1.5f;
    const float G_const = 0.5f;

    CrownEnvelope env;
    env.plantID = 1601u;
    env.center = make_vec3(0.f, 0.f, 5.f);
    env.half_extents = make_vec3(R, R, R);
    env.shape = EnvelopeShape::ELLIPSOID;
    env.leaf_area_total = a * (4.f / 3.f) * float(M_PI) * R * R * R;
    env.leaf_area_density = a;
    env.G_zenith = G_const;
    env.leaf_angle_distribution = LeafAngleDistribution::SPHERICAL;
    env.valid = true;
    scm.setCrownEnvelope(env);

    const vec3 sun = make_vec3(0.f, 0.f, 1.f);
    scm.computePathLengthDistributions(sun, 50000, 60);
    scm.setBand("PAR", 0.f, 0.f, 0.f);
    scm.setDiffuseQuadrature(7, 8);
    scm.setDiffuseRays(2000, 40);
    scm.run("PAR", sun, /*Q0_direct=*/600.f, /*Q0_diffuse=*/300.f);

    CrownResult res = scm.getCrownResult(1601u);
    DOCTEST_REQUIRE(res.f_sun > 0.f);
    DOCTEST_REQUIRE(res.f_sun < 1.f);

    const float LA = env.leaf_area_total;
    const float Q_sunlit_total = res.Q_abs_sunlit * res.f_sun * LA;
    const float Q_shaded_total = res.Q_abs_shaded * res.f_shade * LA;
    const float Q_summed = Q_sunlit_total + Q_shaded_total;
    const float Q_abs_actual = res.Q_abs_direct + res.Q_abs_diffuse;
    DOCTEST_CHECK(std::fabs(Q_summed - Q_abs_actual) < 1e-3f * Q_abs_actual);

    // Sunlit per-leaf flux should exceed shaded (sunlit also gets direct beam).
    DOCTEST_CHECK(res.Q_abs_sunlit > res.Q_abs_shaded);
}

DOCTEST_TEST_CASE("SimpleCanopyModel run() - error cases") {
    Context context;
    PlantArchitecture pa(&context);
    SimpleCanopyModel scm(&context, &pa);
    scm.disableMessages();

    const vec3 sun = make_vec3(0.f, 0.f, 1.f);

    // No envelopes yet.
    DOCTEST_CHECK_THROWS(scm.run("PAR", sun, 100.f));

    // Add an envelope.
    CrownEnvelope env;
    env.plantID = 1u;
    env.center = make_vec3(0.f, 0.f, 1.f);
    env.half_extents = make_vec3(0.5f, 0.5f, 0.5f);
    env.shape = EnvelopeShape::ELLIPSOID;
    env.leaf_area_total = 1.f;
    env.leaf_area_density = 1.f;
    env.G_zenith = 0.5f;
    env.leaf_angle_distribution = LeafAngleDistribution::SPHERICAL;
    env.valid = true;
    scm.setCrownEnvelope(env);

    // No path-length data yet.
    DOCTEST_CHECK_THROWS(scm.run("PAR", sun, 100.f));

    scm.computePathLengthDistributions(sun, 1000, 20);

    // Band not registered.
    DOCTEST_CHECK_THROWS(scm.run("NIR", sun, 100.f));

    scm.setBand("NIR", 0.f, 0.f, 0.f);
    // Now succeeds.
    DOCTEST_CHECK_NOTHROW(scm.run("NIR", sun, 100.f));

    // Sun direction mismatch with stored path-length data → error.
    const vec3 oblique_sun = make_vec3(std::sin(0.7f), 0.f, std::cos(0.7f));
    DOCTEST_CHECK_THROWS(scm.run("NIR", oblique_sun, 100.f));

    // Invalid band properties.
    DOCTEST_CHECK_THROWS(scm.setBand("BAD", 0.7f, 0.5f, 0.18f));
}

namespace {

// A horizontally homogeneous slab: one rectangular-prism envelope that exactly fills a periodic
// unit cell, so every ray crosses the same optical depth G·a·H/cos(theta).
CrownEnvelope makeSlabEnvelope(uint plantID, float Lx, float Ly, float H, float leaf_area_density, float G) {
    CrownEnvelope env;
    env.plantID = plantID;
    env.center = make_vec3(0.f, 0.f, 0.5f * H + 0.1f);
    env.half_extents = make_vec3(0.5f * Lx, 0.5f * Ly, 0.5f * H);
    env.shape = EnvelopeShape::RECT_PRISM;
    env.leaf_area_density = leaf_area_density;
    env.leaf_area_total = leaf_area_density * Lx * Ly * H;
    env.G_zenith = G;
    env.leaf_angle_distribution = LeafAngleDistribution::SPHERICAL;
    env.valid = true;
    return env;
}

void configureSlabModel(SimpleCanopyModel &scm, const CrownEnvelope &env, float Lx, float Ly) {
    scm.disableMessages();
    scm.setCrownEnvelope(env);
    scm.setSamplingMode(SamplingMode::CANOPY_WIDE);
    scm.setLateralBC(LateralBC::PERIODIC);
    scm.setCanopyFootprint(Lx, Ly);
    scm.setCanopyWideRays(20000);
    scm.setCanopyWideDiffuseRays(4000);
}

} // namespace

DOCTEST_TEST_CASE("SimpleCanopyModel scattering - homogeneous slab follows spectral invariants") {
    Context context;
    PlantArchitecture pa(&context);

    const float Lx = 2.f, Ly = 2.f, H = 1.f, a = 2.f, G = 0.5f;
    const float rho = 0.45f, tau = 0.40f;
    const float theta = 30.f * float(M_PI) / 180.f;
    const vec3 sun = make_vec3(std::sin(theta), 0.f, std::cos(theta));
    const float Q0 = 1000.f;

    // For a homogeneous layer of leaf area index L the recollision probability is 1 − i_D/L, with
    // i_D = 2∫(1 − exp(−G·L/μ))μ dμ its interception of isotropic diffuse radiation (Stenberg 2007),
    // and the layer absorbs i0·(1 − ω)/(1 − p·ω) of the beam, i0 = 1 − exp(−G·L/cos θ).
    const double L = a * H;
    const int steps = 4000;
    double i_D = 0.0;
    for (int i = 0; i < steps; ++i) {
        const double mu = (i + 0.5) / steps;
        i_D += 2.0 * -std::expm1(-G * L / mu) * mu / steps;
    }
    const double p_expected = 1.0 - i_D / L;
    const double omega = rho + tau;
    const double beam_on_cell = Q0 * Lx * Ly * std::cos(theta);
    const double expected_black = beam_on_cell * -std::expm1(-G * L / std::cos(theta));
    const double expected_scattering = expected_black * (1.0 - omega) / (1.0 - p_expected * omega);

    SimpleCanopyModel black(&context, &pa);
    configureSlabModel(black, makeSlabEnvelope(2001u, Lx, Ly, H, a, G), Lx, Ly);
    black.setBand("PAR", 0.f, 0.f, 0.f);
    black.run("PAR", sun, Q0, 0.f);
    const CrownResult r_black = black.getCrownResult(2001u);

    SimpleCanopyModel scattering(&context, &pa);
    configureSlabModel(scattering, makeSlabEnvelope(2002u, Lx, Ly, H, a, G), Lx, Ly);
    scattering.setBand("PAR", rho, tau, 0.f);
    scattering.run("PAR", sun, Q0, 0.f);
    const CrownResult r_scat = scattering.getCrownResult(2002u);

    DOCTEST_CHECK(r_black.Q_abs_direct == doctest::Approx(expected_black).epsilon(0.01));
    DOCTEST_CHECK(r_black.recollision_probability == 0.f);
    DOCTEST_CHECK(r_scat.recollision_probability == doctest::Approx(p_expected).epsilon(0.02));
    DOCTEST_CHECK(r_scat.Q_abs_direct == doctest::Approx(expected_scattering).epsilon(0.02));
    DOCTEST_CHECK(r_scat.Q_abs_soil == 0.f);

    // Scattering does not change which leaves are sunlit, only what they absorb.
    DOCTEST_CHECK(r_scat.f_sun == doctest::Approx(r_black.f_sun).epsilon(1e-4));

    // Sunlit and shaded leaves together absorb everything the crown absorbs, and with
    // scattering the shaded leaves receive recollided beam radiation.
    const float leaf_area = makeSlabEnvelope(2002u, Lx, Ly, H, a, G).leaf_area_total;
    const float partitioned = r_scat.Q_abs_sunlit * r_scat.f_sun * leaf_area + r_scat.Q_abs_shaded * (1.f - r_scat.f_sun) * leaf_area;
    DOCTEST_CHECK(partitioned == doctest::Approx(r_scat.Q_abs_crown).epsilon(1e-3));
    DOCTEST_CHECK(r_scat.Q_abs_shaded > 0.f);
    DOCTEST_CHECK(r_black.Q_abs_shaded == doctest::Approx(0.f));
}

DOCTEST_TEST_CASE("SimpleCanopyModel periodic canopy-wide - homogeneous slab absorbs as a horizontal layer") {
    // Under LateralBC::PERIODIC a prism that exactly fills the unit cell is a horizontally
    // homogeneous layer, so black leaves must absorb 1 − exp(−G·a·H/cos θ) of the beam falling on
    // the cell, and the hemispheric integral of that for an isotropic sky. Oblique rays cross into
    // periodic images of the crown, and sky directions not aligned with the cell sample it
    // through a skewed projection.
    Context context;
    PlantArchitecture pa(&context);
    const float Lx = 2.f, Ly = 2.f, H = 1.f, a = 1.f, G = 0.5f;

    SimpleCanopyModel scm(&context, &pa);
    configureSlabModel(scm, makeSlabEnvelope(2051u, Lx, Ly, H, a, G), Lx, Ly);
    scm.setDiffuseQuadrature(18, 8);
    scm.setBand("PAR", 0.f, 0.f, 0.f);

    const float theta = 60.f * float(M_PI) / 180.f;
    const float azimuth = 35.f * float(M_PI) / 180.f;
    const vec3 sun = make_vec3(std::sin(theta) * std::cos(azimuth), std::sin(theta) * std::sin(azimuth), std::cos(theta));
    scm.run("PAR", sun, 1000.f, 0.f);
    const double expected_direct = 1000.0 * Lx * Ly * std::cos(theta) * -std::expm1(-G * a * H / std::cos(theta));
    DOCTEST_CHECK(scm.getCrownResult(2051u).Q_abs_direct == doctest::Approx(expected_direct).epsilon(0.01));

    scm.run("PAR", make_vec3(0.f, 0.f, 1.f), 0.f, 100.f);
    const int steps = 4000;
    double hemispheric_absorptance = 0.0;
    for (int i = 0; i < steps; ++i) {
        const double zenith = (i + 0.5) * 0.5 * M_PI / steps;
        hemispheric_absorptance += 2.0 * -std::expm1(-G * a * H / std::cos(zenith)) * std::cos(zenith) * std::sin(zenith) * 0.5 * M_PI / steps;
    }
    DOCTEST_CHECK(scm.getCrownResult(2051u).Q_abs_diffuse == doctest::Approx(100.0 * Lx * Ly * hemispheric_absorptance).epsilon(0.01));
}

DOCTEST_TEST_CASE("SimpleCanopyModel scattering - one soil bounce under a homogeneous slab") {
    Context context;
    PlantArchitecture pa(&context);

    // Black leaves and a vertical sun keep the expected value analytic: the ground receives
    // Q0·exp(−G·a·H) per unit area and reflects rho_soil of it isotropically, and the slab
    // absorbs 2·∫ (1 − exp(−G·a·H/cos θ)) cos θ sin θ dθ of that upward radiation.
    const float Lx = 2.f, Ly = 2.f, H = 1.f, a = 1.f, G = 0.5f;
    const float rho_soil = 0.3f;
    const float Q0 = 1000.f;

    SimpleCanopyModel scm(&context, &pa);
    configureSlabModel(scm, makeSlabEnvelope(2101u, Lx, Ly, H, a, G), Lx, Ly);
    scm.setDiffuseQuadrature(18, 8);
    scm.setBand("PAR", 0.f, 0.f, rho_soil);
    scm.run("PAR", make_vec3(0.f, 0.f, 1.f), Q0, 0.f);
    const CrownResult result = scm.getCrownResult(2101u);

    const double ground_irradiance = Q0 * std::exp(-G * a * H);
    const int steps = 4000;
    double hemispheric_absorptance = 0.0;
    for (int i = 0; i < steps; ++i) {
        const double theta = (i + 0.5) * 0.5 * M_PI / steps;
        hemispheric_absorptance += 2.0 * -std::expm1(-G * a * H / std::cos(theta)) * std::cos(theta) * std::sin(theta) * 0.5 * M_PI / steps;
    }
    const double expected_soil = rho_soil * ground_irradiance * Lx * Ly * hemispheric_absorptance;

    DOCTEST_CHECK(result.Q_abs_direct == doctest::Approx(Q0 * Lx * Ly * -std::expm1(-G * a * H)).epsilon(0.01));
    DOCTEST_CHECK(result.Q_abs_soil == doctest::Approx(expected_soil).epsilon(0.02));
    DOCTEST_CHECK(result.Q_abs_crown == doctest::Approx(result.Q_abs_direct + result.Q_abs_soil).epsilon(1e-5));
}

DOCTEST_TEST_CASE("SimpleCanopyModel scattering - unsupported configurations throw") {
    Context context;
    PlantArchitecture pa(&context);

    CrownEnvelope env = makeSlabEnvelope(2201u, 2.f, 2.f, 1.f, 1.f, 0.5f);
    const vec3 sun = make_vec3(0.f, 0.f, 1.f);

    DOCTEST_CHECK_THROWS(SimpleCanopyModel(&context, &pa).setBand("PAR", 0.1f, 0.05f, 1.2f));

    // Scattering is only implemented in CANOPY_WIDE mode.
    SimpleCanopyModel per_crown(&context, &pa);
    per_crown.disableMessages();
    per_crown.setCrownEnvelope(env);
    per_crown.computePathLengthDistributions(sun, 1000, 20);
    per_crown.setBand("PAR", 0.1f, 0.05f, 0.f);
    DOCTEST_CHECK_THROWS(per_crown.run("PAR", sun, 100.f, 0.f));
    per_crown.setBand("SOIL", 0.f, 0.f, 0.2f);
    DOCTEST_CHECK_THROWS(per_crown.run("SOIL", sun, 100.f, 0.f));

    // Soil reflection needs a ground area, which DISCARD does not define by itself.
    SimpleCanopyModel discard(&context, &pa);
    discard.disableMessages();
    discard.setCrownEnvelope(env);
    discard.setSamplingMode(SamplingMode::CANOPY_WIDE);
    discard.setCanopyWideRays(2000);
    discard.setBand("PAR", 0.1f, 0.05f, 0.2f);
    DOCTEST_CHECK_THROWS(discard.run("PAR", sun, 100.f, 0.f));
    discard.setGroundArea(100.f);
    DOCTEST_CHECK_NOTHROW(discard.run("PAR", sun, 100.f, 0.f));
    DOCTEST_CHECK(discard.getCrownResult(2201u).Q_abs_soil > 0.f);
}

namespace {

// One crown of 0.02 m leaves (populateBoxLeaves), fit and run canopy-wide in an open field.
void configureLeafCrown(SimpleCanopyModel &scm, const std::vector<uint> &leaves, uint plantID) {
    scm.disableMessages();
    DOCTEST_REQUIRE(scm.fitCrownEnvelopeFromUUIDs(plantID, leaves, EnvelopeShape::ELLIPSOID).valid);
    scm.setSamplingMode(SamplingMode::CANOPY_WIDE);
    scm.setCanopyWideRays(20000);
    scm.setCanopyWideDiffuseRays(4000);
    scm.setDiffuseQuadrature(6, 8);
}

} // namespace

DOCTEST_TEST_CASE("SimpleCanopyModel proxy leaves - created per crown and given each band's sunlit and shaded flux") {
    Context context;
    PlantArchitecture pa(&context);
    const std::vector<uint> leaves = populateBoxLeaves(context, make_vec3(0.f, 0.f, 1.f), make_vec3(0.5f, 0.5f, 0.5f), 3000, 31u);

    SimpleCanopyModel scm(&context, &pa);
    configureLeafCrown(scm, leaves, 3001u);
    DOCTEST_CHECK_THROWS(static_cast<void>(scm.getProxyLeaves(3001u)));
    scm.createProxyLeaves();
    const ProxyLeaves proxy = scm.getProxyLeaves(3001u);
    DOCTEST_CHECK(scm.getAllProxyLeafUUIDs().size() == 2);
    DOCTEST_CHECK(context.doesPrimitiveExist(proxy.sunlit_UUID));
    DOCTEST_CHECK(context.doesPrimitiveExist(proxy.shaded_UUID));

    // The leaves are 0.02 m patches with no parent object, so every leaf length is 0.02 m.
    float object_length = 0.f;
    context.getPrimitiveData(proxy.shaded_UUID, "object_length", object_length);
    DOCTEST_CHECK(object_length == doctest::Approx(0.02f).epsilon(1e-4));

    const vec3 sun = normalize(make_vec3(0.5f, 0.f, 1.f));
    scm.setBand("PAR", 0.f, 0.f, 0.f);
    scm.run("PAR", sun, 500.f, 100.f);
    const CrownResult result = scm.getCrownResult(3001u);
    float sunlit = 0.f, shaded = 0.f;
    context.getPrimitiveData(proxy.sunlit_UUID, "radiation_flux_PAR", sunlit);
    context.getPrimitiveData(proxy.shaded_UUID, "radiation_flux_PAR", shaded);
    DOCTEST_CHECK(sunlit == doctest::Approx(result.Q_abs_sunlit));
    DOCTEST_CHECK(shaded == doctest::Approx(result.Q_abs_shaded));
    DOCTEST_CHECK(sunlit > shaded);

    // Creating the proxies again replaces them.
    scm.createProxyLeaves();
    DOCTEST_CHECK(!context.doesPrimitiveExist(proxy.sunlit_UUID));
    DOCTEST_CHECK(scm.getAllProxyLeafUUIDs().size() == 2);

    // Injected envelopes have no leaves to take a leaf length and material from.
    SimpleCanopyModel injected(&context, &pa);
    injected.disableMessages();
    injected.setCrownEnvelope(makeSlabEnvelope(3002u, 2.f, 2.f, 1.f, 1.f, 0.5f));
    DOCTEST_CHECK_THROWS(injected.createProxyLeaves());
}

DOCTEST_TEST_CASE("SimpleCanopyModel canopy-wide - leaves are classified sunlit by sun position in a band without direct beam") {
    // The proxies of a band without a direct beam (NIR diffuse, longwave) must be split between the
    // same sunlit and shaded leaves as the direct-beam band.
    Context context;
    PlantArchitecture pa(&context);
    const std::vector<uint> leaves = populateBoxLeaves(context, make_vec3(0.f, 0.f, 1.f), make_vec3(0.5f, 0.5f, 0.5f), 3000, 32u);
    SimpleCanopyModel scm(&context, &pa);
    configureLeafCrown(scm, leaves, 3101u);
    scm.setBand("PAR", 0.f, 0.f, 0.f);
    const vec3 sun = normalize(make_vec3(0.5f, 0.f, 1.f));

    scm.run("PAR", sun, 500.f, 0.f);
    const float f_sun_direct = scm.getCrownResult(3101u).f_sun;
    scm.run("PAR", sun, 0.f, 100.f);
    const CrownResult diffuse_only = scm.getCrownResult(3101u);
    DOCTEST_CHECK(diffuse_only.f_sun == doctest::Approx(f_sun_direct).epsilon(1e-4));
    DOCTEST_CHECK(diffuse_only.f_sun < 0.9f);
    DOCTEST_CHECK(diffuse_only.Q_abs_shaded > 0.f);
    DOCTEST_CHECK(diffuse_only.Q_abs_sunlit > diffuse_only.Q_abs_shaded);

    // With the sun below the horizon every leaf is sunlit by convention.
    scm.run("PAR", make_vec3(0.f, 0.f, -1.f), 0.f, 100.f);
    DOCTEST_CHECK(scm.getCrownResult(3101u).f_sun == 1.f);
}

DOCTEST_TEST_CASE("SimpleCanopyModel proxy leaves - longwave and scaling up to the plant") {
    Context context;
    PlantArchitecture pa(&context);
    const std::vector<uint> leaves = populateBoxLeaves(context, make_vec3(0.f, 0.f, 1.f), make_vec3(0.5f, 0.5f, 0.5f), 3000, 33u);
    SimpleCanopyModel scm(&context, &pa);
    configureLeafCrown(scm, leaves, 3201u);
    scm.setBand("PAR", 0.f, 0.f, 0.f);
    const vec3 sun = normalize(make_vec3(0.5f, 0.f, 1.f));

    DOCTEST_CHECK_THROWS(scm.runLongwave("LW", sun, 300.f, 295.f, 295.f, 0.97f, 0.95f));
    scm.createProxyLeaves();
    scm.run("PAR", sun, 500.f, 100.f);
    const CrownResult par = scm.getCrownResult(3201u);
    const ProxyLeaves proxy = scm.getProxyLeaves(3201u);

    // Sky, leaves and a black ground all at one temperature: every leaf absorbs 2·ε·σT⁴ whatever it sees.
    const float T = 295.f;
    const float emission = 5.670374e-8f * std::pow(T, 4.f);
    scm.runLongwave("LW", sun, emission, T, T, 0.97f, 1.f);
    float sunlit = 0.f, shaded = 0.f, emissivity = 0.f;
    context.getPrimitiveData(proxy.sunlit_UUID, "radiation_flux_LW", sunlit);
    context.getPrimitiveData(proxy.shaded_UUID, "radiation_flux_LW", shaded);
    context.getPrimitiveData(proxy.shaded_UUID, "emissivity_LW", emissivity);
    DOCTEST_CHECK(sunlit == doctest::Approx(2.f * 0.97f * emission).epsilon(1e-4));
    DOCTEST_CHECK(shaded == doctest::Approx(2.f * 0.97f * emission).epsilon(1e-4));
    DOCTEST_CHECK(emissivity == doctest::Approx(0.97f));

    // A cold sky: sunlit leaves, at the outside of the crown, see more of it and absorb less.
    scm.runLongwave("LW", sun, 0.7f * emission, T, T, 0.97f, 1.f);
    context.getPrimitiveData(proxy.sunlit_UUID, "radiation_flux_LW", sunlit);
    context.getPrimitiveData(proxy.shaded_UUID, "radiation_flux_LW", shaded);
    DOCTEST_CHECK(sunlit < shaded);
    DOCTEST_CHECK(shaded < 2.f * 0.97f * emission);

    // An isolated crown symmetric top to bottom, above flat ground, sees as much ground as sky: a ground
    // of the sky's exitance (with the leaves at ~0 K) gives the crown as much longwave as the sky does.
    const float leaf_area_crown = scm.getCrownEnvelope(3201u).leaf_area_total;
    auto crownLongwave = [&]() {
        float sunlit_flux = 0.f, shaded_flux = 0.f;
        context.getPrimitiveData(proxy.sunlit_UUID, "radiation_flux_LW", sunlit_flux);
        context.getPrimitiveData(proxy.shaded_UUID, "radiation_flux_LW", shaded_flux);
        return sunlit_flux * par.f_sun * leaf_area_crown + shaded_flux * (1.f - par.f_sun) * leaf_area_crown;
    };
    scm.runLongwave("LW", sun, emission, 1.f, 1.f, 1.f, 1.f);
    const float from_sky = crownLongwave();
    scm.runLongwave("LW", sun, 0.f, 1.f, T, 1.f, 1.f);
    const float from_ground = crownLongwave();
    DOCTEST_CHECK(from_ground == doctest::Approx(from_sky).epsilon(0.05));
    // A ground 15 K warmer than the leaves and sky adds longwave.
    scm.runLongwave("LW", sun, emission, T, T + 15.f, 0.97f, 0.95f);
    context.getPrimitiveData(proxy.shaded_UUID, "radiation_flux_LW", shaded);
    DOCTEST_CHECK(shaded > 2.f * 0.97f * emission);

    // The longwave pass leaves the last run's results in place.
    DOCTEST_CHECK(scm.getCrownResult(3201u).Q_abs_crown == doctest::Approx(par.Q_abs_crown));

    SimpleCanopyModel per_crown(&context, &pa);
    per_crown.disableMessages();
    DOCTEST_REQUIRE(per_crown.fitCrownEnvelopeFromUUIDs(3299u, leaves, EnvelopeShape::ELLIPSOID).valid);
    per_crown.createProxyLeaves();
    DOCTEST_CHECK_THROWS(per_crown.runLongwave("LW", sun, emission, T, T, 0.97f, 0.95f));

    // Scaling up: fluxes per unit leaf area times the class leaf areas.
    DOCTEST_CHECK_THROWS(static_cast<void>(scm.getPlantLeafExchange(3201u)));
    const std::vector<std::pair<uint, float>> per_area = {{proxy.sunlit_UUID, 10.f}, {proxy.shaded_UUID, 4.f}};
    for (const auto &value : per_area) {
        context.setPrimitiveData(value.first, "net_photosynthesis", value.second);
        context.setPrimitiveData(value.first, "latent_flux", 100.f * value.second);
        context.setPrimitiveData(value.first, "sensible_flux", -value.second);
        context.setPrimitiveData(value.first, "temperature", 290.f + value.second);
    }
    const PlantLeafExchange exchange = scm.getPlantLeafExchange(3201u);
    const float leaf_area = scm.getCrownEnvelope(3201u).leaf_area_total;
    const float sunlit_area = par.f_sun * leaf_area;
    const float shaded_area = leaf_area - sunlit_area;
    DOCTEST_CHECK(exchange.leaf_area == doctest::Approx(leaf_area));
    DOCTEST_CHECK(exchange.sunlit_leaf_area == doctest::Approx(sunlit_area));
    DOCTEST_CHECK(exchange.net_photosynthesis == doctest::Approx(10.f * sunlit_area + 4.f * shaded_area));
    DOCTEST_CHECK(exchange.latent_flux == doctest::Approx(1000.f * sunlit_area + 400.f * shaded_area));
    DOCTEST_CHECK(exchange.transpiration == doctest::Approx(exchange.latent_flux / 44000.f));
    DOCTEST_CHECK(exchange.sensible_flux == doctest::Approx(-10.f * sunlit_area - 4.f * shaded_area));
    DOCTEST_CHECK(exchange.mean_leaf_temperature == doctest::Approx((300.f * sunlit_area + 294.f * shaded_area) / leaf_area));
}

DOCTEST_TEST_CASE("SimpleCanopyModel proxy leaves - represented leaf area for the canopy airspace") {
    // Each proxy carries the leaf area of its class, so that the energy balance's canopy airspace model weights the
    // proxies as the leaves they stand in for. The split follows the sunlit fraction of the last run.
    Context context;
    PlantArchitecture pa(&context);
    const std::vector<uint> leaves = populateBoxLeaves(context, make_vec3(0.f, 0.f, 1.f), make_vec3(0.5f, 0.5f, 0.5f), 3000, 34u);
    SimpleCanopyModel scm(&context, &pa);
    configureLeafCrown(scm, leaves, 3301u);
    scm.setBand("PAR", 0.f, 0.f, 0.f);
    scm.createProxyLeaves();
    const ProxyLeaves proxy = scm.getProxyLeaves(3301u);
    const float leaf_area = scm.getCrownEnvelope(3301u).leaf_area_total;

    auto representedArea = [&](uint UUID) {
        float value = -1.f;
        context.getPrimitiveData(UUID, "represented_leaf_area", value);
        return value;
    };
    for (const vec3 &sun : {normalize(make_vec3(0.5f, 0.f, 1.f)), normalize(make_vec3(1.f, 0.f, 0.3f))}) {
        scm.run("PAR", sun, 500.f, 100.f);
        const float f_sun = scm.getCrownResult(3301u).f_sun;
        DOCTEST_REQUIRE(f_sun > 0.05f);
        DOCTEST_REQUIRE(f_sun < 0.95f);
        DOCTEST_CHECK(representedArea(proxy.sunlit_UUID) == doctest::Approx(f_sun * leaf_area).epsilon(1e-5));
        DOCTEST_CHECK(representedArea(proxy.shaded_UUID) == doctest::Approx((1.f - f_sun) * leaf_area).epsilon(1e-5));
    }

    // Plants fit as a group share one pair of proxies, which represent the leaf area of the whole group.
    const std::vector<uint> plantIDs = {3311u, 3312u};
    std::vector<std::vector<uint>> group_leaves(2);
    for (int i = 0; i < 2; ++i) {
        group_leaves[i] = populateBoxLeaves(context, make_vec3(5.f + float(i), 0.f, 1.f), make_vec3(0.5f, 0.5f, 0.5f), 1000 * (i + 1), 35u + uint(i));
    }
    SimpleCanopyModel grouped(&context, &pa);
    grouped.disableMessages();
    DOCTEST_REQUIRE(grouped.fitGroupEnvelopeFromUUIDs(plantIDs, group_leaves, EnvelopeShape::RECT_PRISM).valid);
    grouped.setSamplingMode(SamplingMode::CANOPY_WIDE);
    grouped.setCanopyWideRays(20000);
    grouped.setCanopyWideDiffuseRays(4000);
    grouped.setBand("PAR", 0.f, 0.f, 0.f);
    grouped.createProxyLeaves();
    grouped.run("PAR", normalize(make_vec3(0.5f, 0.f, 1.f)), 500.f, 100.f);
    const ProxyLeaves group_proxy = grouped.getProxyLeaves(3311u);
    DOCTEST_CHECK(grouped.getAllProxyLeafUUIDs().size() == 2);
    float group_leaf_area = 0.f;
    for (const std::vector<uint> &plant_leaves : group_leaves) {
        for (uint UUID : plant_leaves) {
            group_leaf_area += context.getPrimitiveArea(UUID);
        }
    }
    DOCTEST_CHECK(representedArea(group_proxy.sunlit_UUID) + representedArea(group_proxy.shaded_UUID) == doctest::Approx(group_leaf_area).epsilon(1e-4));
}

DOCTEST_TEST_CASE("SimpleCanopyModel terrain - blocks the sun and the sky") {
    Context context;
    PlantArchitecture pa(&context);
    const std::vector<uint> leaves = populateBoxLeaves(context, make_vec3(0.f, 0.f, 1.f), make_vec3(0.5f, 0.5f, 0.5f), 2000, 41u);
    const vec3 sun = normalize(make_vec3(1.f, 0.f, 1.f));  // from +x

    SimpleCanopyModel open(&context, &pa);
    configureLeafCrown(open, leaves, 4001u);
    open.setBand("PAR", 0.f, 0.f, 0.f);
    open.run("PAR", sun, 500.f, 100.f);
    const CrownResult r_open = open.getCrownResult(4001u);
    DOCTEST_REQUIRE(r_open.Q_abs_direct > 0.f);
    DOCTEST_REQUIRE(r_open.Q_abs_diffuse > 0.f);

    // Flat terrain below the crown changes nothing.
    const std::vector<uint> ground = context.addTile(make_vec3(0.f, 0.f, 0.f), make_vec2(40.f, 40.f), nullrotation, make_int2(8, 8));
    SimpleCanopyModel flat(&context, &pa);
    configureLeafCrown(flat, leaves, 4001u);
    flat.setTerrain(ground);
    flat.setBand("PAR", 0.f, 0.f, 0.f);
    flat.run("PAR", sun, 500.f, 100.f);
    DOCTEST_CHECK(flat.getCrownResult(4001u).Q_abs_direct == doctest::Approx(r_open.Q_abs_direct).epsilon(1e-4));
    DOCTEST_CHECK(flat.getCrownResult(4001u).Q_abs_diffuse == doctest::Approx(r_open.Q_abs_diffuse).epsilon(1e-4));

    // Terrain over the crown (an overhang) blocks the sun and the whole sky.
    const uint roof = context.addPatch(make_vec3(0.f, 0.f, 3.f), make_vec2(1000.f, 1000.f));
    SimpleCanopyModel covered(&context, &pa);
    configureLeafCrown(covered, leaves, 4001u);
    covered.setTerrain({roof});
    covered.setBand("PAR", 0.f, 0.f, 0.f);
    covered.run("PAR", sun, 500.f, 100.f);
    const CrownResult r_covered = covered.getCrownResult(4001u);
    DOCTEST_CHECK(r_covered.Q_abs_direct == 0.f);
    DOCTEST_CHECK(r_covered.Q_abs_diffuse == 0.f);
    DOCTEST_CHECK(r_covered.f_sun == 0.f);

    // A wall on the side away from the sun hides part of the sky but not the sun.
    const uint wall = context.addPatch(make_vec3(-1.f, 0.f, 5.f), make_vec2(10.f, 60.f), make_SphericalCoord(0.5f * float(M_PI), 0.5f * float(M_PI)));
    SimpleCanopyModel walled(&context, &pa);
    configureLeafCrown(walled, leaves, 4001u);
    walled.setTerrain({wall});
    walled.setBand("PAR", 0.f, 0.f, 0.f);
    walled.run("PAR", sun, 500.f, 100.f);
    const CrownResult r_walled = walled.getCrownResult(4001u);
    DOCTEST_CHECK(r_walled.Q_abs_direct == doctest::Approx(r_open.Q_abs_direct).epsilon(1e-4));
    DOCTEST_CHECK(r_walled.Q_abs_diffuse < 0.85f * r_open.Q_abs_diffuse);
    DOCTEST_CHECK(r_walled.Q_abs_diffuse > 0.4f * r_open.Q_abs_diffuse);
}

DOCTEST_TEST_CASE("SimpleCanopyModel terrain - soil reflection from the terrain surface") {
    Context context;
    PlantArchitecture pa(&context);
    const std::vector<uint> leaves = populateBoxLeaves(context, make_vec3(0.f, 0.f, 1.f), make_vec3(0.5f, 0.5f, 0.5f), 2000, 42u);
    const std::vector<uint> ground = context.addTile(make_vec3(0.f, 0.f, 0.f), make_vec2(20.f, 20.f), nullrotation, make_int2(40, 40));
    const vec3 sun = normalize(make_vec3(0.3f, 0.f, 1.f));

    // Uniform-ground estimate: the ground area's mean irradiance.
    SimpleCanopyModel uniform(&context, &pa);
    configureLeafCrown(uniform, leaves, 4101u);
    uniform.setGroundArea(400.f);
    uniform.setBand("PAR", 0.f, 0.f, 0.3f);
    uniform.run("PAR", sun, 500.f, 100.f);
    const float Q_soil_uniform = uniform.getCrownResult(4101u).Q_abs_soil;

    // From the terrain: the ground under the crown is shaded by it, so it reflects less up into it.
    SimpleCanopyModel terrain(&context, &pa);
    configureLeafCrown(terrain, leaves, 4101u);
    terrain.setTerrain(ground);
    terrain.setBand("PAR", 0.f, 0.f, 0.3f);
    terrain.run("PAR", sun, 500.f, 100.f);
    const CrownResult result = terrain.getCrownResult(4101u);
    DOCTEST_CHECK(result.Q_abs_soil > 0.4f * Q_soil_uniform);
    DOCTEST_CHECK(result.Q_abs_soil < Q_soil_uniform);
    DOCTEST_CHECK(result.Q_abs_direct == doctest::Approx(uniform.getCrownResult(4101u).Q_abs_direct).epsilon(1e-4));

    // Unsupported combinations.
    SimpleCanopyModel periodic(&context, &pa);
    configureLeafCrown(periodic, leaves, 4102u);
    periodic.setTerrain(ground);
    periodic.setLateralBC(LateralBC::PERIODIC);
    periodic.setCanopyFootprint(4.f, 4.f);
    periodic.setBand("PAR", 0.f, 0.f, 0.f);
    DOCTEST_CHECK_THROWS(periodic.run("PAR", sun, 500.f, 100.f));
    DOCTEST_CHECK_THROWS(terrain.setTerrain({999999u}));
}

DOCTEST_TEST_CASE("SimpleCanopyModel terrain - reflection from ground above the crown's horizon") {
    // A crown 2 m above a 35 degree slope with the sun normal to the slope receives the same reflected
    // radiation as the same crown 2 m above level ground with the sun overhead: the scene is the same up
    // to a rotation. On the slope, part of the ground the crown sees is above its horizon, and its
    // reflected radiation arrives travelling down.
    const float slope_deg = 35.f;
    auto reflected = [&](float slope_angle) {
        Context context;
        PlantArchitecture pa(&context);
        const vec3 normal = make_vec3(-std::sin(slope_angle), 0.f, std::cos(slope_angle));
        const vec3 crown_center = 2.f * normal;
        const std::vector<uint> leaves = populateBoxLeaves(context, crown_center, make_vec3(0.5f, 0.5f, 0.5f), 2000, 43u);
        std::vector<uint> terrain;
        const int cells = 60;
        const float half = 60.f, cell = 2.f * half / cells;
        auto height = [&](float x) { return std::tan(slope_angle) * x; };
        for (int i = 0; i < cells; ++i) {
            for (int j = 0; j < cells; ++j) {
                const float x0 = -half + i * cell, y0 = -half + j * cell;
                terrain.push_back(context.addTriangle(make_vec3(x0, y0, height(x0)), make_vec3(x0 + cell, y0, height(x0 + cell)), make_vec3(x0 + cell, y0 + cell, height(x0 + cell))));
                terrain.push_back(context.addTriangle(make_vec3(x0, y0, height(x0)), make_vec3(x0 + cell, y0 + cell, height(x0 + cell)), make_vec3(x0, y0 + cell, height(x0))));
            }
        }
        SimpleCanopyModel scm(&context, &pa);
        configureLeafCrown(scm, leaves, 4201u);
        scm.setDiffuseQuadrature(12, 16);
        scm.setTerrain(terrain);
        scm.setBand("PAR", 0.f, 0.f, 0.5f);
        scm.run("PAR", normal, 1000.f, 0.f);
        return scm.getCrownResult(4201u).Q_abs_soil;
    };
    const float level = reflected(0.f);
    const float sloped = reflected(slope_deg * float(M_PI) / 180.f);
    DOCTEST_REQUIRE(level > 0.f);
    DOCTEST_CHECK(sloped == doctest::Approx(level).epsilon(0.08));
}

DOCTEST_TEST_CASE("SimpleCanopyModel terrain - reflection from undulating ground") {
    // A 3 x 3 grid of tree-sized crowns over 1.5 m undulations of 20 m wavelength absorbs nearly as much
    // reflected radiation as over flat ground (the leaf-resolved radiation model gives a ratio of 0.98 for
    // a 3 x 3 almond orchard). Low-angle rays from the ground to a crown cross several undulations, and
    // the radiation they carry comes from the ground surface they leave last before the crown.
    auto reflected = [&](float amplitude) {
        Context context;
        PlantArchitecture pa(&context);
        auto height = [&](float x, float y) { return amplitude * std::sin(2.f * float(M_PI) * x / 20.f) * std::cos(2.f * float(M_PI) * y / 20.f); };
        SimpleCanopyModel scm(&context, &pa);
        scm.disableMessages();
        uint plantID = 4301u;
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                const float x = 6.f * float(i), y = 6.f * float(j);
                const std::vector<uint> leaves = populateBoxLeaves(context, make_vec3(x, y, height(x, y) + 2.5f), make_vec3(1.2f, 1.2f, 1.2f), 1500, 45u + plantID);
                DOCTEST_REQUIRE(scm.fitCrownEnvelopeFromUUIDs(plantID++, leaves, EnvelopeShape::ELLIPSOID).valid);
            }
        }
        std::vector<uint> terrain;
        const int cells = 90;
        const float half = 45.f, cell = 2.f * half / cells;
        for (int i = 0; i < cells; ++i) {
            for (int j = 0; j < cells; ++j) {
                const float x0 = -half + i * cell, y0 = -half + j * cell;
                const vec3 v00 = make_vec3(x0, y0, height(x0, y0)), v10 = make_vec3(x0 + cell, y0, height(x0 + cell, y0));
                const vec3 v11 = make_vec3(x0 + cell, y0 + cell, height(x0 + cell, y0 + cell)), v01 = make_vec3(x0, y0 + cell, height(x0, y0 + cell));
                terrain.push_back(context.addTriangle(v00, v10, v11));
                terrain.push_back(context.addTriangle(v00, v11, v01));
            }
        }
        scm.setSamplingMode(SamplingMode::CANOPY_WIDE);
        scm.setCanopyWideRays(50000);
        scm.setCanopyWideDiffuseRays(20000);
        scm.setDiffuseQuadrature(9, 12);
        scm.setTerrain(terrain);
        scm.setBand("PAR", 0.f, 0.f, 0.3f);
        const float zenith = 50.f * float(M_PI) / 180.f;
        scm.run("PAR", make_vec3(std::sin(zenith), 0.f, std::cos(zenith)), 1000.f, 0.f);
        float total = 0.f;
        for (uint id = 4301u; id < plantID; ++id) {
            total += scm.getCrownResult(id).Q_abs_soil;
        }
        return total;
    };
    const float flat = reflected(0.f);
    const float undulating = reflected(1.5f);
    DOCTEST_REQUIRE(flat > 0.f);
    DOCTEST_CHECK(undulating > 0.88f * flat);
    DOCTEST_CHECK(undulating < 1.05f * flat);
}

DOCTEST_TEST_CASE("SimpleCanopyModel per-crown - no direct beam with the sun below the horizon") {
    Context context;
    PlantArchitecture pa(&context);
    const std::vector<uint> leaves = populateBoxLeaves(context, make_vec3(0.f, 0.f, 1.f), make_vec3(0.5f, 0.5f, 0.5f), 2000, 61u);
    SimpleCanopyModel scm(&context, &pa);
    scm.disableMessages();
    DOCTEST_REQUIRE(scm.fitCrownEnvelopeFromUUIDs(5101u, leaves, EnvelopeShape::RECT_PRISM).valid);
    scm.setBand("B", 0.f, 0.f, 0.f);

    // A direct flux given with the sun below the horizon reaches no leaves, and every leaf is sunlit by
    // convention, as in canopy-wide mode.
    const vec3 sun_down = normalize(make_vec3(0.3f, 0.f, -1.f));
    scm.computePathLengthDistributions(sun_down, 20000, 40);
    scm.run("B", sun_down, 500.f, 0.f);
    DOCTEST_CHECK(scm.getCrownResult(5101u).Q_abs_direct == 0.f);
    DOCTEST_CHECK(scm.getCrownResult(5101u).f_sun == 1.f);

    // No path-length data is needed then.
    SimpleCanopyModel fresh(&context, &pa);
    fresh.disableMessages();
    DOCTEST_REQUIRE(fresh.fitCrownEnvelopeFromUUIDs(5102u, leaves, EnvelopeShape::RECT_PRISM).valid);
    fresh.setBand("B", 0.f, 0.f, 0.f);
    DOCTEST_CHECK_NOTHROW(fresh.run("B", sun_down, 500.f, 0.f));
}

DOCTEST_TEST_CASE("SimpleCanopyModel per-crown - path-length data follows the envelopes") {
    Context context;
    PlantArchitecture pa(&context);
    pa.disableMessages();
    pa.loadPlantModelFromLibrary("bean");
    const uint plantID = pa.buildPlantInstanceFromLibrary(make_vec3(0.f, 0.f, 0.f), 30.f);
    const std::vector<uint> box_leaves = populateBoxLeaves(context, make_vec3(3.f, 0.f, 1.f), make_vec3(0.5f, 0.5f, 0.5f), 2000, 62u);

    SimpleCanopyModel scm(&context, &pa);
    scm.disableMessages();
    scm.fitCrownEnvelopes(std::vector<uint>{plantID}, EnvelopeShape::ELLIPSOID);
    DOCTEST_REQUIRE(scm.fitCrownEnvelopeFromUUIDs(5201u, box_leaves, EnvelopeShape::RECT_PRISM).valid);
    scm.setBand("B", 0.f, 0.f, 0.f);
    const vec3 sun_1 = normalize(make_vec3(0.3f, 0.f, 1.f));
    const vec3 sun_2 = normalize(make_vec3(-0.5f, 0.2f, 1.f));
    scm.computePathLengthDistributions(sun_1, 5000, 30);
    scm.run("B", sun_1, 500.f, 0.f);

    // A plant whose refit fails (its leaves were removed) loses its envelope; its old path-length data
    // must not make later runs at another sun direction fail.
    context.deleteObject(pa.getPlantLeafObjectIDs(plantID));
    scm.fitCrownEnvelopes(std::vector<uint>{plantID}, EnvelopeShape::ELLIPSOID);
    DOCTEST_CHECK_THROWS(static_cast<void>(scm.getCrownEnvelope(plantID)));
    scm.computePathLengthDistributions(sun_2, 5000, 30);
    DOCTEST_CHECK_NOTHROW(scm.run("B", sun_2, 500.f, 0.f));

    // A crown refit or injected since the path lengths were computed has none for its new envelope, and
    // running the direct beam without them is an error rather than a silently missing (or stale) result.
    DOCTEST_REQUIRE(scm.fitCrownEnvelopeFromUUIDs(5201u, box_leaves, EnvelopeShape::ELLIPSOID).valid);
    DOCTEST_CHECK_THROWS_WITH_AS(scm.run("B", sun_2, 500.f, 0.f), doctest::Contains("has no path-length data"), std::runtime_error);
    scm.computePathLengthDistributions(sun_2, 5000, 30);
    DOCTEST_CHECK_NOTHROW(scm.run("B", sun_2, 500.f, 0.f));
    scm.setCrownEnvelope(makeSlabEnvelope(5202u, 1.f, 1.f, 1.f, 1.f, 0.5f));
    DOCTEST_CHECK_THROWS_WITH_AS(scm.run("B", sun_2, 500.f, 0.f), doctest::Contains("has no path-length data"), std::runtime_error);
    // Diffuse-only runs need no path-length data.
    DOCTEST_CHECK_NOTHROW(scm.run("B", sun_2, 0.f, 100.f));
}

DOCTEST_TEST_CASE("SimpleCanopyModel leaf-angle distributions - G of injected envelopes") {
    // Closed forms: G(0) = ∫ g cos θ_L dθ_L and G(90°) = (2/π) ∫ g sin θ_L dθ_L.
    DOCTEST_CHECK(leafAngleDistributionG(LeafAngleDistribution::SPHERICAL, 1.f) == doctest::Approx(0.5f).epsilon(1e-3));
    DOCTEST_CHECK(leafAngleDistributionG(LeafAngleDistribution::SPHERICAL, 0.3f) == doctest::Approx(0.5f).epsilon(1e-3));
    DOCTEST_CHECK(leafAngleDistributionG(LeafAngleDistribution::PLANOPHILE, 1.f) == doctest::Approx(8.f / (3.f * float(M_PI))).epsilon(1e-3));
    DOCTEST_CHECK(leafAngleDistributionG(LeafAngleDistribution::PLANOPHILE, 0.f) == doctest::Approx(8.f / (3.f * float(M_PI) * float(M_PI))).epsilon(2e-3));
    DOCTEST_CHECK(leafAngleDistributionG(LeafAngleDistribution::ERECTOPHILE, 1.f) == doctest::Approx(4.f / (3.f * float(M_PI))).epsilon(1e-3));
    DOCTEST_CHECK(leafAngleDistributionG(LeafAngleDistribution::UNIFORM, 1.f) == doctest::Approx(2.f / float(M_PI)).epsilon(1e-3));
    DOCTEST_CHECK(leafAngleDistributionG(LeafAngleDistribution::PLANOPHILE, -1.f) == doctest::Approx(leafAngleDistributionG(LeafAngleDistribution::PLANOPHILE, 1.f)));
    DOCTEST_CHECK_THROWS(static_cast<void>(leafAngleDistributionG(LeafAngleDistribution::FROM_LEAVES, 1.f)));

    Context context;
    PlantArchitecture pa(&context);
    SimpleCanopyModel scm(&context, &pa);
    scm.disableMessages();
    scm.setSamplingMode(SamplingMode::CANOPY_WIDE);
    scm.setCanopyWideRays(2000);
    scm.setBand("PAR", 0.f, 0.f, 0.f);

    // An injected envelope without leaves must name its distribution.
    CrownEnvelope env = makeSlabEnvelope(4401u, 2.f, 2.f, 1.f, 1.f, 0.5f);
    env.leaf_angle_distribution = LeafAngleDistribution::FROM_LEAVES;
    DOCTEST_CHECK_THROWS(scm.setCrownEnvelope(env));

    // G follows the distribution in each direction.
    env.leaf_angle_distribution = LeafAngleDistribution::PLANOPHILE;
    scm.setCrownEnvelope(env);
    DOCTEST_CHECK(scm.getCrownEnvelope(4401u).G_zenith == doctest::Approx(8.f / (3.f * float(M_PI))).epsilon(1e-3));
    scm.run("PAR", make_vec3(0.f, 0.f, 1.f), 100.f, 0.f);
    DOCTEST_CHECK(scm.getCrownResult(4401u).G == doctest::Approx(8.f / (3.f * float(M_PI))).epsilon(1e-3));
    const vec3 oblique = normalize(make_vec3(1.f, 0.f, 1.f));
    scm.run("PAR", oblique, 100.f, 0.f);
    DOCTEST_CHECK(scm.getCrownResult(4401u).G == doctest::Approx(leafAngleDistributionG(LeafAngleDistribution::PLANOPHILE, oblique.z)).epsilon(1e-4));
    DOCTEST_CHECK(scm.getCrownResult(4401u).G < 0.8f * 8.f / (3.f * float(M_PI)));

    // Beta distributions in the plantarchitecture parameterization, θ_L/(π/2) ~ Beta(ν, μ).
    DOCTEST_CHECK(leafAngleBetaDistributionG(1.f, 1.f, 1.f) == doctest::Approx(leafAngleDistributionG(LeafAngleDistribution::UNIFORM, 1.f)).epsilon(1e-3));
    DOCTEST_CHECK(leafAngleBetaDistributionG(1.f, 1.f, 0.4f) == doctest::Approx(leafAngleDistributionG(LeafAngleDistribution::UNIFORM, 0.4f)).epsilon(1e-3));
    for (float cos_zenith : {1.f, 0.6f, 0.1f}) {
        DOCTEST_CHECK(leafAngleBetaDistributionG(1.101f, 1.930f, cos_zenith) == doctest::Approx(0.5f).epsilon(0.03));  // close to spherical
    }
    const float planophile_vertical = leafAngleBetaDistributionG(2.770f, 1.172f, 1.f);
    DOCTEST_CHECK(planophile_vertical > 0.75f);
    DOCTEST_CHECK(planophile_vertical < 0.95f);
    DOCTEST_CHECK(leafAngleBetaDistributionG(2.770f, 1.172f, 0.f) < 0.5f);
    DOCTEST_CHECK_THROWS(static_cast<void>(leafAngleBetaDistributionG(0.f, 1.f, 1.f)));
    DOCTEST_CHECK_THROWS(static_cast<void>(leafAngleDistributionG(LeafAngleDistribution::BETA, 1.f)));

    CrownEnvelope beta = makeSlabEnvelope(4403u, 2.f, 2.f, 1.f, 1.f, 0.5f);
    beta.leaf_angle_distribution = LeafAngleDistribution::BETA;
    DOCTEST_CHECK_THROWS(scm.setCrownEnvelope(beta));  // parameters not set
    beta.Beta_mu_inclination = 2.770f;
    beta.Beta_nu_inclination = 1.172f;
    scm.setCrownEnvelope(beta);
    DOCTEST_CHECK(scm.getCrownEnvelope(4403u).G_zenith == doctest::Approx(planophile_vertical).epsilon(1e-4));
    scm.run("PAR", oblique, 100.f, 0.f);
    DOCTEST_CHECK(scm.getCrownResult(4403u).G == doctest::Approx(leafAngleBetaDistributionG(2.770f, 1.172f, oblique.z)).epsilon(1e-4));

    // A fit envelope reshaped and injected again keeps G from its leaves.
    const std::vector<uint> leaves = populateBoxLeaves(context, make_vec3(5.f, 0.f, 1.f), make_vec3(0.5f, 0.5f, 0.5f), 500, 46u);
    CrownEnvelope fit = scm.fitCrownEnvelopeFromUUIDs(4402u, leaves, EnvelopeShape::RECT_PRISM);
    fit.half_extents = 1.1f * fit.half_extents;
    DOCTEST_CHECK_NOTHROW(scm.setCrownEnvelope(fit));
}

DOCTEST_TEST_CASE("SimpleCanopyModel leaf-angle distributions - Beta parameters match plantarchitecture's convention") {
    // Leaves set to a Beta inclination distribution by plantarchitecture give, through the fit, nearly the
    // G of leafAngleBetaDistributionG for the same parameters. The blades are not flat (their facets spread
    // around the leaf's inclination), so the agreement is approximate.
    for (const auto &parameters : {std::make_pair(2.770f, 1.172f), std::make_pair(1.172f, 2.770f)}) {
        Context context;
        PlantArchitecture pa(&context);
        pa.disableMessages();
        pa.loadPlantModelFromLibrary("bean");
        const uint plantID = pa.buildPlantInstanceFromLibrary(make_vec3(0.f, 0.f, 0.f), 40.f);
        pa.setPlantLeafElevationAngleDistribution(plantID, parameters.first, parameters.second);

        SimpleCanopyModel scm(&context, &pa);
        scm.disableMessages();
        scm.fitCrownEnvelopes(std::vector<uint>{plantID}, EnvelopeShape::ELLIPSOID);
        const float G_leaves = scm.getCrownEnvelope(plantID).G_zenith;
        const float G_beta = leafAngleBetaDistributionG(parameters.first, parameters.second, 1.f);
        DOCTEST_CHECK(G_leaves == doctest::Approx(G_beta).epsilon(0.08));
    }
}

DOCTEST_TEST_CASE("SimpleCanopyModel leaf-angle distributions - tabulated G") {
    Context context;
    PlantArchitecture pa(&context);
    SimpleCanopyModel scm(&context, &pa);
    scm.disableMessages();

    // A table of a de Wit distribution's G, independent of azimuth, reproduces it between the nodes.
    CrownEnvelope env = makeSlabEnvelope(4501u, 2.f, 2.f, 1.f, 1.f, 0.5f);
    env.leaf_angle_distribution = LeafAngleDistribution::TABULATED;
    for (int i = 0; i < 19; ++i) {
        env.tabulated_G.push_back(leafAngleDistributionG(LeafAngleDistribution::PLANOPHILE, std::cos(deg2rad(5.f * float(i)))));
    }
    scm.setCrownEnvelope(env);
    DOCTEST_CHECK(scm.getCrownEnvelope(4501u).G_zenith == doctest::Approx(leafAngleDistributionG(LeafAngleDistribution::PLANOPHILE, 1.f)));
    for (float zenith_deg : {12.5f, 47.f, 83.f}) {
        const vec3 direction = make_vec3(std::sin(deg2rad(zenith_deg)), 0.3f, std::cos(deg2rad(zenith_deg)));
        const float expected = leafAngleDistributionG(LeafAngleDistribution::PLANOPHILE, normalize(direction).z);
        DOCTEST_CHECK(scm.getCrownG(4501u, direction) == doctest::Approx(expected).epsilon(0.005));
        DOCTEST_CHECK(scm.getCrownG(4501u, -1.f * direction) == doctest::Approx(scm.getCrownG(4501u, direction)));
    }

    // Malformed tables are rejected: not whole rows, negative, or not averaging 1/2 over the hemisphere.
    CrownEnvelope bad = env;
    bad.tabulated_G_N_azimuth = 4;
    DOCTEST_CHECK_THROWS(scm.setCrownEnvelope(bad));
    bad = env;
    bad.tabulated_G[3] = -0.1f;
    DOCTEST_CHECK_THROWS(scm.setCrownEnvelope(bad));
    bad = env;
    std::fill(bad.tabulated_G.begin(), bad.tabulated_G.end(), 1.f);
    DOCTEST_CHECK_THROWS(scm.setCrownEnvelope(bad));
    bad.tabulated_G.clear();
    DOCTEST_CHECK_THROWS(scm.setCrownEnvelope(bad));

    // Leaves all tilted 60 degrees towards +x have a G that depends on azimuth. Their fitted G, tabulated
    // over zenith and azimuth and injected for an envelope without leaves, gives the same G and absorption.
    std::vector<uint> leaves;
    std::mt19937 rng(47u);
    std::uniform_real_distribution<float> unit(-1.f, 1.f);
    for (int i = 0; i < 2000; ++i) {
        leaves.push_back(context.addPatch(make_vec3(5.f + 0.5f * unit(rng), 0.5f * unit(rng), 1.f + 0.5f * unit(rng)), make_vec2(0.02f, 0.02f),
                                          make_SphericalCoord(deg2rad(60.f), 0.5f * float(M_PI))));
    }
    SimpleCanopyModel fitted(&context, &pa);
    fitted.disableMessages();
    const CrownEnvelope fit = fitted.fitCrownEnvelopeFromUUIDs(4502u, leaves, EnvelopeShape::RECT_PRISM);
    DOCTEST_REQUIRE(fit.valid);
    const vec3 towards_tilt = normalize(make_vec3(1.f, 0.f, 0.6f));
    const vec3 across_tilt = normalize(make_vec3(0.f, 1.f, 0.6f));
    DOCTEST_CHECK(fitted.getCrownG(4502u, towards_tilt) > 1.3f * fitted.getCrownG(4502u, across_tilt));

    constexpr uint N_zenith = 19, N_azimuth = 36;
    CrownEnvelope injected = fit;
    injected.plantID = 4503u;
    injected.leaf_angle_distribution = LeafAngleDistribution::TABULATED;
    injected.tabulated_G_N_azimuth = N_azimuth;
    for (uint i = 0; i < N_zenith; ++i) {
        const float zenith = deg2rad(90.f * float(i) / float(N_zenith - 1));
        for (uint j = 0; j < N_azimuth; ++j) {
            const float azimuth = 2.f * float(M_PI) * float(j) / float(N_azimuth);
            injected.tabulated_G.push_back(fitted.getCrownG(4502u, make_vec3(std::sin(zenith) * std::cos(azimuth), std::sin(zenith) * std::sin(azimuth), std::cos(zenith))));
        }
    }
    SimpleCanopyModel tabulated(&context, &pa);
    tabulated.disableMessages();
    tabulated.setCrownEnvelope(injected);
    for (const vec3 &direction : {towards_tilt, across_tilt, normalize(make_vec3(-0.4f, 0.7f, 0.3f))}) {
        DOCTEST_CHECK(tabulated.getCrownG(4503u, direction) == doctest::Approx(fitted.getCrownG(4502u, direction)).epsilon(0.02));
    }
    for (SimpleCanopyModel *model : {&fitted, &tabulated}) {
        model->setSamplingMode(SamplingMode::CANOPY_WIDE);
        model->setCanopyWideRays(20000);
        model->setBand("PAR", 0.f, 0.f, 0.f);
        model->run("PAR", towards_tilt, 500.f, 0.f);
    }
    DOCTEST_CHECK(tabulated.getCrownResult(4503u).Q_abs_crown == doctest::Approx(fitted.getCrownResult(4502u).Q_abs_crown).epsilon(0.02));

    // Proxy leaves of an envelope without leaves need its leaf length, leaf ellipse and leaf inclination.
    DOCTEST_CHECK_THROWS(tabulated.createProxyLeaves());
    injected.leaf_length = 0.05f;
    tabulated.setCrownEnvelope(injected);
    DOCTEST_CHECK_THROWS(tabulated.createProxyLeaves());
    injected.leaf_ellipse_length = 0.08f;
    tabulated.setCrownEnvelope(injected);
    DOCTEST_CHECK_THROWS(tabulated.createProxyLeaves());  // width and inclination missing
    injected.leaf_ellipse_width = 0.1f;
    injected.leaf_inclination = deg2rad(30.f);
    tabulated.setCrownEnvelope(injected);
    DOCTEST_CHECK_THROWS(tabulated.createProxyLeaves());  // width larger than length
    injected.leaf_ellipse_width = 0.04f;
    tabulated.setCrownEnvelope(injected);
    tabulated.createProxyLeaves();
    const uint proxy_UUID = tabulated.getProxyLeaves(4503u).sunlit_UUID;
    float object_length = 0.f, leaf_length = 0.f, leaf_width = 0.f;
    context.getPrimitiveData(proxy_UUID, "object_length", object_length);
    context.getPrimitiveData(proxy_UUID, "leaf_length", leaf_length);
    context.getPrimitiveData(proxy_UUID, "leaf_width", leaf_width);
    DOCTEST_CHECK(object_length == doctest::Approx(0.05f));
    DOCTEST_CHECK(leaf_length == doctest::Approx(0.08f));
    DOCTEST_CHECK(leaf_width == doctest::Approx(0.04f));
    DOCTEST_CHECK(context.getPrimitiveNormal(proxy_UUID).z == doctest::Approx(std::cos(deg2rad(30.f))).epsilon(1e-5));
}

DOCTEST_TEST_CASE("SimpleCanopyModel proxy leaves - leaf ellipse and inclination of the fitted leaves") {
    // The proxies carry the leaves' equivalent ellipse, as the "Graefe" boundary-layer conductance model takes it, and are
    // tilted to the leaves' inclination. Every leaf here is a 6 x 2 cm tile tilted 35 degrees about its long axis, at a random
    // azimuth, so the crown's effective ellipse is that of one leaf.
    Context context;
    PlantArchitecture pa(&context);
    std::mt19937 rng(51u);
    std::uniform_real_distribution<float> unit(-0.5f, 0.5f);
    std::uniform_real_distribution<float> azimuth(0.f, float(2.0 * M_PI));
    const float tilt = deg2rad(35.f);
    std::vector<uint> leaves;
    std::vector<uint> leaf_objIDs;
    for (int i = 0; i < 800; ++i) {
        const uint objID = context.addTileObject(nullorigin, make_vec2(0.06f, 0.02f), nullrotation, make_int2(3, 1));
        context.rotateObject(objID, tilt, "x");
        context.rotateObject(objID, azimuth(rng), "z");
        context.translateObject(objID, make_vec3(unit(rng), unit(rng), 1.f + unit(rng)));
        leaf_objIDs.push_back(objID);
        const std::vector<uint> UUIDs = context.getObjectPrimitiveUUIDs(objID);
        leaves.insert(leaves.end(), UUIDs.begin(), UUIDs.end());
    }
    SimpleCanopyModel scm(&context, &pa);
    scm.disableMessages();
    DOCTEST_REQUIRE(scm.fitCrownEnvelopeFromUUIDs(3501u, leaves, EnvelopeShape::ELLIPSOID).valid);
    scm.createProxyLeaves();
    const ProxyLeaves proxy = scm.getProxyLeaves(3501u);

    const BLConductanceModel::LeafEllipse ellipse = BLConductanceModel::getLeafEllipse(&context, context.getObjectPrimitiveUUIDs(leaf_objIDs.front()));
    for (uint UUID : {proxy.sunlit_UUID, proxy.shaded_UUID}) {
        float leaf_length = 0.f, leaf_width = 0.f, object_length = 0.f;
        context.getPrimitiveData(UUID, "leaf_length", leaf_length);
        context.getPrimitiveData(UUID, "leaf_width", leaf_width);
        context.getPrimitiveData(UUID, "object_length", object_length);
        DOCTEST_CHECK(leaf_length == doctest::Approx(ellipse.length).epsilon(1e-4));
        DOCTEST_CHECK(leaf_width == doctest::Approx(ellipse.width).epsilon(1e-4));
        DOCTEST_CHECK(object_length == doctest::Approx(std::sqrt(0.06f * 0.02f)).epsilon(1e-4));
        DOCTEST_CHECK(context.getPrimitiveNormal(UUID).z == doctest::Approx(std::cos(tilt)).epsilon(1e-4));
        DOCTEST_CHECK(context.getPrimitiveArea(UUID) == doctest::Approx(1e-4f).epsilon(1e-4));
    }

    // Leaf dimensions set on the leaves take precedence, as in the boundary-layer conductance plug-in.
    context.setPrimitiveData(leaves, "leaf_length", 0.1f);
    context.setPrimitiveData(leaves, "leaf_width", 0.05f);
    SimpleCanopyModel overridden(&context, &pa);
    overridden.disableMessages();
    DOCTEST_REQUIRE(overridden.fitCrownEnvelopeFromUUIDs(3502u, leaves, EnvelopeShape::ELLIPSOID).valid);
    overridden.createProxyLeaves();
    float leaf_length = 0.f, leaf_width = 0.f;
    context.getPrimitiveData(overridden.getProxyLeaves(3502u).sunlit_UUID, "leaf_length", leaf_length);
    context.getPrimitiveData(overridden.getProxyLeaves(3502u).sunlit_UUID, "leaf_width", leaf_width);
    DOCTEST_CHECK(leaf_length == doctest::Approx(0.1f));
    DOCTEST_CHECK(leaf_width == doctest::Approx(0.05f));

    // An envelope may override one of the ellipse dimensions only together with the other.
    CrownEnvelope partial = scm.getCrownEnvelope(3501u);
    partial.leaf_ellipse_length = 0.07f;
    SimpleCanopyModel partial_model(&context, &pa);
    partial_model.disableMessages();
    DOCTEST_REQUIRE(partial_model.fitCrownEnvelopeFromUUIDs(3501u, leaves, EnvelopeShape::ELLIPSOID).valid);
    partial_model.setCrownEnvelope(partial);
    DOCTEST_CHECK_THROWS(partial_model.createProxyLeaves());
}

namespace {

// Spherical crown of radius 1 m and leaf area density 1.5 m^2/m^3 with spherical leaf angles (G = 0.5), so
// the optical depth from its center is 0.75 in every direction.
CrownEnvelope makeFruitTestCrown(uint plantID) {
    CrownEnvelope env = makeBareEnvelope(plantID, EnvelopeShape::ELLIPSOID, make_vec3(0.f, 0.f, 5.f), make_vec3(1.f, 1.f, 1.f), 0.f);
    env.leaf_area_density = 1.5f;
    env.leaf_area_total = 1.5f * (4.f / 3.f) * float(M_PI);
    return env;
}

// Relative height and depth of a point in an envelope, as defined by FruitDistribution.
void fruitRelativeHeightDepth(const CrownEnvelope &env, const vec3 &point, float &height, float &depth) {
    const vec3 d = point - env.center;
    const float c = std::cos(env.rotation_phi), s = std::sin(env.rotation_phi);
    const float x = (c * d.x + s * d.y) / env.half_extents.x;
    const float y = (-s * d.x + c * d.y) / env.half_extents.y;
    const float z = d.z / env.half_extents.z;
    height = 0.5f * (z + 1.f);
    if (env.shape == EnvelopeShape::ELLIPSOID) {
        depth = 1.f - std::sqrt(x * x + y * y) / std::sqrt(std::max(1e-12f, 1.f - z * z));
    } else {
        depth = 1.f - std::max(std::fabs(x), std::fabs(y));
    }
}

}  // namespace

DOCTEST_TEST_CASE("SimpleCanopyModel fruit probes - sun probability and sky view inside a crown are analytic") {
    Context context;
    PlantArchitecture pa(&context);
    SimpleCanopyModel scm(&context, &pa);
    scm.disableMessages();
    scm.setCrownEnvelope(makeFruitTestCrown(5001u));
    scm.setSamplingMode(SamplingMode::CANOPY_WIDE);
    scm.setCanopyWideRays(20000);
    scm.setCanopyWideDiffuseRays(5000);
    scm.setBand("PAR", 0.f, 0.f, 0.f);
    // At the crown's center and far outside it.
    scm.addFruitProbes(5001u, {make_vec3(0.f, 0.f, 5.f), make_vec3(50.f, 0.f, 5.f)}, 0.02f);
    const std::vector<FruitProbe> probes = scm.getFruitProbes(5001u);
    DOCTEST_REQUIRE(probes.size() == 2);
    DOCTEST_CHECK(scm.getAllFruitProxyUUIDs().size() == 4);
    float object_length = 0.f;
    uint twosided = 1;
    context.getPrimitiveData(probes[0].sunlit_UUID, "object_length", object_length);
    context.getPrimitiveData(probes[0].sunlit_UUID, "twosided_flag", twosided);
    DOCTEST_CHECK(object_length == doctest::Approx(0.02f));
    DOCTEST_CHECK(twosided == 0u);
    DOCTEST_CHECK(context.getPrimitiveTwosidedFlag(probes[0].sunlit_UUID) == 0u);
    DOCTEST_CHECK(context.getPrimitiveTwosidedFlag(probes[0].shaded_UUID) == 0u);

    // Without a fruit absorptivity for the band, run() refuses to write the fruit proxies.
    const vec3 sun = make_vec3(0.f, 0.f, 1.f);
    DOCTEST_CHECK_THROWS(scm.run("PAR", sun, 400.f, 100.f));
    const float alpha = 0.8f;
    scm.setFruitAbsorptivity("PAR", alpha);
    scm.run("PAR", sun, 400.f, 100.f);

    // A sphere intercepts the beam over a quarter of its surface and an open sky of horizontal irradiance E
    // as E/2 per unit surface; inside the crown both are attenuated by exp(-0.75). Black leaves and soil.
    const float transmittance = std::exp(-0.75f);
    float sunlit = 0.f, shaded = 0.f;
    context.getPrimitiveData(probes[0].sunlit_UUID, "radiation_flux_PAR", sunlit);
    context.getPrimitiveData(probes[0].shaded_UUID, "radiation_flux_PAR", shaded);
    DOCTEST_CHECK(shaded == doctest::Approx(alpha * 100.f * 0.5f * transmittance).epsilon(0.01));
    DOCTEST_CHECK(sunlit - shaded == doctest::Approx(alpha * 0.25f * 400.f).epsilon(1e-4));
    context.getPrimitiveData(probes[1].sunlit_UUID, "radiation_flux_PAR", sunlit);
    context.getPrimitiveData(probes[1].shaded_UUID, "radiation_flux_PAR", shaded);
    DOCTEST_CHECK(shaded == doctest::Approx(alpha * 100.f * 0.5f).epsilon(0.01));

    // Sunlit probabilities, and the temperature summaries built on them (proxy temperatures set by hand).
    context.setPrimitiveData(probes[0].sunlit_UUID, "temperature", 310.f);
    context.setPrimitiveData(probes[0].shaded_UUID, "temperature", 300.f);
    DOCTEST_CHECK_THROWS(static_cast<void>(scm.getFruitProbeStates(5001u)));
    context.setPrimitiveData(probes[1].sunlit_UUID, "temperature", 315.f);
    context.setPrimitiveData(probes[1].shaded_UUID, "temperature", 305.f);
    const std::vector<FruitProbeState> states = scm.getFruitProbeStates(5001u);
    DOCTEST_REQUIRE(states.size() == 2);
    DOCTEST_CHECK(states[0].sunlit_probability == doctest::Approx(transmittance).epsilon(1e-4));
    DOCTEST_CHECK(states[1].sunlit_probability == doctest::Approx(1.f));
    const PlantFruitTemperature fruit = scm.getPlantFruitTemperature(5001u);
    DOCTEST_CHECK(fruit.fruit_count == doctest::Approx(2.f));
    DOCTEST_CHECK(fruit.sunlit_fraction == doctest::Approx(0.5f * (transmittance + 1.f)).epsilon(1e-4));
    DOCTEST_CHECK(fruit.mean_temperature == doctest::Approx(0.5f * (transmittance * 310.f + (1.f - transmittance) * 300.f + 315.f)).epsilon(1e-5));
    DOCTEST_CHECK(fruit.mean_sunlit_temperature == doctest::Approx((transmittance * 310.f + 315.f) / (transmittance + 1.f)).epsilon(1e-5));
    DOCTEST_CHECK(fruit.mean_shaded_temperature == doctest::Approx(300.f));
    // Above 308 K: the first fruit when it is in the sun, the second always.
    DOCTEST_CHECK(scm.getFruitFractionAbove(5001u, 308.f) == doctest::Approx(0.5f * (transmittance + 1.f)).epsilon(1e-4));

    // A sun below the horizon reaches no fruit.
    scm.run("PAR", make_vec3(0.f, 0.6f, -0.8f), 400.f, 100.f);
    context.getPrimitiveData(probes[1].sunlit_UUID, "radiation_flux_PAR", sunlit);
    context.getPrimitiveData(probes[1].shaded_UUID, "radiation_flux_PAR", shaded);
    DOCTEST_CHECK(sunlit == doctest::Approx(shaded));
    DOCTEST_CHECK(scm.getFruitProbeStates(5001u)[1].sunlit_probability == 0.f);

    scm.clearFruitProbes();
    DOCTEST_CHECK(scm.getFruitProbes(5001u).empty());
    DOCTEST_CHECK(!context.doesPrimitiveExist(probes[0].sunlit_UUID));
}

DOCTEST_TEST_CASE("SimpleCanopyModel fruit probes - longwave from the sky, the ground and the leaves") {
    Context context;
    PlantArchitecture pa(&context);
    SimpleCanopyModel scm(&context, &pa);
    scm.disableMessages();
    scm.setCrownEnvelope(makeFruitTestCrown(5002u));
    scm.setSamplingMode(SamplingMode::CANOPY_WIDE);
    scm.addFruitProbes(5002u, {make_vec3(0.f, 0.f, 5.f), make_vec3(50.f, 0.f, 5.f)}, 0.05f);
    const vec3 sun = make_vec3(0.f, 0.f, 1.f);
    const float sky = 350.f, T_leaf = 300.f, T_ground = 315.f, emissivity_ground = 0.95f, emissivity_fruit = 0.9f;
    // runLongwave works with fruit probes alone, but needs the fruit emissivity of the band.
    DOCTEST_CHECK_THROWS(scm.runLongwave("LW", sun, sky, T_leaf, T_ground, 0.97f, emissivity_ground));
    scm.setFruitAbsorptivity("LW", emissivity_fruit);
    scm.runLongwave("LW", sun, sky, T_leaf, T_ground, 0.97f, emissivity_ground);

    const float sigma = 5.670374e-8f;
    const float ground = emissivity_ground * sigma * std::pow(T_ground, 4.f);
    const float leaves = sigma * std::pow(T_leaf, 4.f);
    const float transmittance = std::exp(-0.75f);
    const std::vector<FruitProbe> probes = scm.getFruitProbes(5002u);
    float inside = 0.f, inside_shaded = 0.f, outside = 0.f, emissivity = 0.f;
    context.getPrimitiveData(probes[0].sunlit_UUID, "radiation_flux_LW", inside);
    context.getPrimitiveData(probes[0].shaded_UUID, "radiation_flux_LW", inside_shaded);
    context.getPrimitiveData(probes[1].sunlit_UUID, "radiation_flux_LW", outside);
    context.getPrimitiveData(probes[1].sunlit_UUID, "emissivity_LW", emissivity);
    DOCTEST_CHECK(inside == doctest::Approx(emissivity_fruit * (0.5f * transmittance * (sky + ground) + (1.f - transmittance) * leaves)).epsilon(0.01));
    DOCTEST_CHECK(inside_shaded == doctest::Approx(inside));
    DOCTEST_CHECK(outside == doctest::Approx(emissivity_fruit * 0.5f * (sky + ground)).epsilon(0.01));
    DOCTEST_CHECK(emissivity == doctest::Approx(emissivity_fruit));
}

DOCTEST_TEST_CASE("SimpleCanopyModel fruit probes - placement from a height and depth distribution") {
    Context context;
    PlantArchitecture pa(&context);
    SimpleCanopyModel scm(&context, &pa);
    scm.disableMessages();
    CrownEnvelope ellipsoid = makeBareEnvelope(5003u, EnvelopeShape::ELLIPSOID, make_vec3(1.f, 2.f, 3.f), make_vec3(1.5f, 0.8f, 1.2f), 0.4f);
    CrownEnvelope prism = makeBareEnvelope(5004u, EnvelopeShape::RECT_PRISM, make_vec3(-4.f, 0.f, 2.f), make_vec3(0.5f, 2.f, 1.f), -0.3f);
    scm.setCrownEnvelope(ellipsoid);
    scm.setCrownEnvelope(prism);

    // A quarter of the fruit in the outer half of the third height quarter, the rest in the inner half of the bottom quarter.
    FruitDistribution distribution;
    distribution.N_height = 4;
    distribution.N_depth = 2;
    distribution.fraction.assign(8, 0.f);
    distribution.fraction[2 * 2 + 0] = 1.f;
    distribution.fraction[0 * 2 + 1] = 3.f;
    const uint N = 2000;
    for (const CrownEnvelope &env : {ellipsoid, prism}) {
        scm.addFruitProbesFromDistribution(env.plantID, distribution, N, 0.03f, 7u);
        const std::vector<FruitProbe> probes = scm.getFruitProbes(env.plantID);
        DOCTEST_REQUIRE(probes.size() == N);
        uint upper = 0, lower = 0, misplaced = 0;
        for (const FruitProbe &probe : probes) {
            float height = 0.f, depth = 0.f;
            fruitRelativeHeightDepth(env, probe.position, height, depth);
            if (height >= 0.5f - 1e-4f && height <= 0.75f + 1e-4f && depth >= -1e-4f && depth <= 0.5f + 1e-4f) {
                ++upper;
            } else if (height >= -1e-4f && height <= 0.25f + 1e-4f && depth >= 0.5f - 1e-4f && depth <= 1.f + 1e-4f) {
                ++lower;
            } else {
                ++misplaced;
            }
            DOCTEST_CHECK(probe.diameter == doctest::Approx(0.03f));
        }
        DOCTEST_CHECK(misplaced == 0u);
        DOCTEST_CHECK(double(upper) / double(N) == doctest::Approx(0.25).epsilon(0.1));
        DOCTEST_CHECK(double(lower) / double(N) == doctest::Approx(0.75).epsilon(0.05));
    }

    // Uniform by volume: with one bin, half the probes of an ellipsoid lie within 0.7937 of its relative radius.
    scm.clearFruitProbes();
    FruitDistribution uniform;
    uniform.fraction = {1.f};
    scm.addFruitProbesFromDistribution(5003u, uniform, N, 0.03f, 11u);
    uint inner = 0;
    for (const FruitProbe &probe : scm.getFruitProbes(5003u)) {
        const vec3 d = probe.position - ellipsoid.center;
        const float c = std::cos(ellipsoid.rotation_phi), s = std::sin(ellipsoid.rotation_phi);
        const float x = (c * d.x + s * d.y) / ellipsoid.half_extents.x;
        const float y = (-s * d.x + c * d.y) / ellipsoid.half_extents.y;
        const float z = d.z / ellipsoid.half_extents.z;
        if (x * x + y * y + z * z < std::pow(0.5f, 2.f / 3.f)) {
            ++inner;
        }
    }
    DOCTEST_CHECK(double(inner) / double(N) == doctest::Approx(0.5).epsilon(0.06));

    // Malformed input.
    FruitDistribution bad = distribution;
    bad.fraction.pop_back();
    DOCTEST_CHECK_THROWS(scm.addFruitProbesFromDistribution(5003u, bad, 10, 0.03f));
    bad = distribution;
    bad.fraction[0] = -1.f;
    DOCTEST_CHECK_THROWS(scm.addFruitProbesFromDistribution(5003u, bad, 10, 0.03f));
    bad.fraction.assign(8, 0.f);
    DOCTEST_CHECK_THROWS(scm.addFruitProbesFromDistribution(5003u, bad, 10, 0.03f));
    DOCTEST_CHECK_THROWS(scm.addFruitProbesFromDistribution(5003u, distribution, 10, 0.f));
    DOCTEST_CHECK_THROWS(scm.addFruitProbesFromDistribution(9999u, distribution, 10, 0.03f));
    DOCTEST_CHECK_THROWS(scm.addFruitProbes(5003u, {make_vec3(0.f, 0.f, 0.f)}, -1.f));
    DOCTEST_CHECK_THROWS(scm.setFruitAbsorptivity("PAR", 1.5f));
}

DOCTEST_TEST_CASE("SimpleCanopyModel fruit probes - proxies stay one-sided when a renamed material shares their color") {
    // The plant architecture plug-in renames the automatic materials of its organs (e.g. a black peduncle). The
    // Context keeps the automatic label pointing at the renamed material, so a new black patch takes that
    // material, whose two-sided flag overrides the primitive data. Fruit proxies must remain one-sided.
    Context context;
    PlantArchitecture pa(&context);
    const uint organ = context.addPatch(make_vec3(0.f, 0.f, 0.f), make_vec2(0.1f, 0.1f));
    context.renameMaterial(context.getPrimitiveMaterialLabel(organ), "renamed_organ_material");
    context.setMaterialTwosidedFlag("renamed_organ_material", 1);
    SimpleCanopyModel scm(&context, &pa);
    scm.disableMessages();
    scm.setCrownEnvelope(makeFruitTestCrown(5006u));
    scm.addFruitProbes(5006u, {make_vec3(0.f, 0.f, 5.f)}, 0.05f);
    const FruitProbe probe = scm.getFruitProbes(5006u).front();
    DOCTEST_CHECK(context.getPrimitiveTwosidedFlag(probe.sunlit_UUID) == 0u);
    DOCTEST_CHECK(context.getPrimitiveTwosidedFlag(probe.shaded_UUID) == 0u);
    DOCTEST_CHECK(context.getPrimitiveTwosidedFlag(organ) == 1u);
}

DOCTEST_TEST_CASE("SimpleCanopyModel fruit probes - shading by other fruit given as a transmittance") {
    // A fruit in open air, half of whose view is hidden by other fruit in every direction.
    Context context;
    PlantArchitecture pa(&context);
    SimpleCanopyModel scm(&context, &pa);
    scm.disableMessages();
    scm.setCrownEnvelope(makeFruitTestCrown(5007u));
    scm.setSamplingMode(SamplingMode::CANOPY_WIDE);
    scm.setCanopyWideRays(20000);
    scm.setCanopyWideDiffuseRays(5000);
    scm.setBand("PAR", 0.f, 0.f, 0.f);
    const float alpha = 0.8f;
    scm.setFruitAbsorptivity("PAR", alpha);
    DOCTEST_CHECK_THROWS(scm.addFruitProbes(5007u, {make_vec3(50.f, 0.f, 5.f)}, 0.02f, 0.f));
    scm.addFruitProbes(5007u, {make_vec3(50.f, 0.f, 5.f)}, 0.02f, 0.5f);
    const FruitProbe probe = scm.getFruitProbes(5007u).front();
    DOCTEST_CHECK(probe.fruit_transmittance == doctest::Approx(0.5f));
    scm.run("PAR", make_vec3(0.f, 0.f, 1.f), 400.f, 100.f);
    // Sky 100 x 1/2 x 0.5; beam 400/4 x 0.5 (in the sun with probability 1); the other fruit fill half of the
    // view (a view of 1/2 per unit exitance) and reflect (1 - alpha) of the irradiance 25 + 50.
    const float irradiance = 100.f * 0.5f * 0.5f;
    const float beam = 0.25f * 400.f * 0.5f;
    const float neighbors = (1.f - alpha) * (irradiance + beam) * 0.5f;
    float sunlit = 0.f, shaded = 0.f;
    context.getPrimitiveData(probe.sunlit_UUID, "radiation_flux_PAR", sunlit);
    context.getPrimitiveData(probe.shaded_UUID, "radiation_flux_PAR", shaded);
    DOCTEST_CHECK(shaded == doctest::Approx(alpha * (irradiance + neighbors)).epsilon(0.01));
    DOCTEST_CHECK(sunlit - shaded == doctest::Approx(alpha * beam).epsilon(1e-4));
    context.setPrimitiveData(probe.sunlit_UUID, "temperature", 300.f);
    context.setPrimitiveData(probe.shaded_UUID, "temperature", 300.f);
    const FruitProbeState state = scm.getFruitProbeStates(5007u).front();
    DOCTEST_CHECK(state.sunlit_probability == doctest::Approx(1.f));
    DOCTEST_CHECK(state.sun_fruit_transmittance == doctest::Approx(0.5f));
}

DOCTEST_TEST_CASE("SimpleCanopyModel fruit probes - fruit from plant geometry shade one another") {
    Context context;
    context.seedRandomGenerator(3);
    PlantArchitecture pa(&context);
    pa.disableMessages();
    pa.loadPlantModelFromLibrary("apple");
    const uint plantID = pa.buildPlantInstanceFromLibrary(make_vec3(0.f, 0.f, 0.f), 600);
    const std::vector<uint> fruit = pa.getPlantFruitObjectIDs(plantID);
    DOCTEST_REQUIRE(fruit.size() >= 2);

    // Two apples moved far from the tree, one 1.5 diameters straight above the other.
    auto center = [&](uint objID) {
        vec3 lo, hi;
        context.getObjectBoundingBox(objID, lo, hi);
        return 0.5f * (lo + hi);
    };
    vec3 lo, hi;
    context.getObjectBoundingBox(fruit[0], lo, hi);
    const float size = hi.z - lo.z;
    const vec3 lower_position = make_vec3(100.f, 100.f, 10.f);
    context.translateObject(fruit[0], lower_position - center(fruit[0]));
    context.translateObject(fruit[1], lower_position + make_vec3(0.f, 0.f, 1.5f * size) - center(fruit[1]));

    SimpleCanopyModel scm(&context, &pa);
    scm.disableMessages();
    scm.fitCrownEnvelopes({plantID}, EnvelopeShape::ELLIPSOID);
    scm.setSamplingMode(SamplingMode::CANOPY_WIDE);
    scm.setCanopyWideRays(20000);
    scm.setCanopyWideDiffuseRays(5000);
    scm.setBand("PAR", 0.f, 0.f, 0.f);
    scm.setFruitAbsorptivity("PAR", 0.85f);
    scm.addFruitProbesFromPlant(plantID);
    const std::vector<FruitProbe> probes = scm.getFruitProbes(plantID);
    // An apple is one closed surface: one probe per fruit.
    DOCTEST_REQUIRE(probes.size() == fruit.size());

    scm.run("PAR", make_vec3(0.f, 0.f, 1.f), 400.f, 100.f);
    for (const FruitProbe &probe : probes) {
        context.setPrimitiveData(probe.sunlit_UUID, "temperature", 300.f);
        context.setPrimitiveData(probe.shaded_UUID, "temperature", 300.f);
    }
    const std::vector<FruitProbeState> states = scm.getFruitProbeStates(plantID);
    auto probeNear = [&](const vec3 &position) {
        size_t nearest = 0;
        for (size_t i = 1; i < states.size(); ++i) {
            if ((states[i].position - position).magnitude() < (states[nearest].position - position).magnitude()) nearest = i;
        }
        return nearest;
    };
    const size_t lower = probeNear(lower_position);
    const size_t upper = probeNear(lower_position + make_vec3(0.f, 0.f, 1.5f * size));
    DOCTEST_REQUIRE(lower != upper);
    // The upper apple is in full sun: its own surface does not shade it. The lower one is under it.
    DOCTEST_CHECK(states[upper].sun_fruit_transmittance == doctest::Approx(1.f));
    DOCTEST_CHECK(states[lower].sun_fruit_transmittance < 0.3f);
    DOCTEST_CHECK(states[upper].sunlit_probability == doctest::Approx(1.f));
    // The upper apple also hides part of the lower one's sky.
    float lower_shaded = 0.f, upper_shaded = 0.f;
    context.getPrimitiveData(probes[lower].shaded_UUID, "radiation_flux_PAR", lower_shaded);
    context.getPrimitiveData(probes[upper].shaded_UUID, "radiation_flux_PAR", upper_shaded);
    DOCTEST_CHECK(lower_shaded < 0.95f * upper_shaded);

    // Moving the shading apple away (as after growth) is caught only by clearing and adding the probes again.
    scm.clearFruitProbes();
    context.translateObject(fruit[1], make_vec3(10.f, 0.f, 0.f));
    scm.addFruitProbesFromPlant(plantID);
    scm.run("PAR", make_vec3(0.f, 0.f, 1.f), 400.f, 100.f);
    for (const FruitProbe &probe : scm.getFruitProbes(plantID)) {
        context.setPrimitiveData(probe.sunlit_UUID, "temperature", 300.f);
        context.setPrimitiveData(probe.shaded_UUID, "temperature", 300.f);
    }
    DOCTEST_CHECK(scm.getFruitProbeStates(plantID)[lower].sun_fruit_transmittance == doctest::Approx(1.f));
}

DOCTEST_TEST_CASE("SimpleCanopyModel fruit probes - the open parts of a fruit belong to it") {
    // A tomato is a closed body with an open calyx; the calyx is not a fruit of its own.
    Context context;
    context.seedRandomGenerator(7);
    PlantArchitecture pa(&context);
    pa.disableMessages();
    pa.loadPlantModelFromLibrary("tomato");
    // 120 days so the plant has set fruit for any seed (at 100 days some seeds give a plant without fruit).
    const uint plantID = pa.buildPlantInstanceFromLibrary(make_vec3(0.f, 0.f, 0.f), 120);
    const std::vector<uint> fruit = pa.getPlantFruitObjectIDs(plantID);
    DOCTEST_REQUIRE(!fruit.empty());
    SimpleCanopyModel scm(&context, &pa);
    scm.disableMessages();
    scm.addFruitProbesFromPlant(plantID);
    const std::vector<FruitProbe> probes = scm.getFruitProbes(plantID);
    DOCTEST_CHECK(probes.size() == fruit.size());
    size_t primitives = 0;
    for (const FruitProbe &probe : probes) {
        primitives += probe.source_UUIDs.size();
    }
    DOCTEST_CHECK(primitives == context.getObjectPrimitiveUUIDs(fruit).size());
}

DOCTEST_TEST_CASE("SimpleCanopyModel fruit probes - require canopy-wide sampling") {
    Context context;
    PlantArchitecture pa(&context);
    SimpleCanopyModel scm(&context, &pa);
    scm.disableMessages();
    scm.setCrownEnvelope(makeFruitTestCrown(5005u));
    const vec3 sun = make_vec3(0.f, 0.f, 1.f);
    scm.computePathLengthDistributions(sun, 5000, 20);
    scm.setBand("PAR", 0.f, 0.f, 0.f);
    scm.setFruitAbsorptivity("PAR", 0.8f);
    scm.addFruitProbes(5005u, {make_vec3(0.f, 0.f, 5.f)}, 0.02f);
    DOCTEST_CHECK_THROWS(scm.run("PAR", sun, 400.f, 100.f));
    // A probe whose plant has no envelope.
    scm.setSamplingMode(SamplingMode::CANOPY_WIDE);
    scm.addFruitProbes(7777u, {make_vec3(0.f, 0.f, 5.f)}, 0.02f);
    DOCTEST_CHECK_THROWS(scm.run("PAR", sun, 400.f, 100.f));
}

int SimpleCanopyModel::selfTest(int argc, char **argv) {
    doctest::Context context;
    context.applyCommandLine(argc, argv);
    int res = context.run();
    if (context.shouldExit()) {
        return res;
    }
    return res;
}
