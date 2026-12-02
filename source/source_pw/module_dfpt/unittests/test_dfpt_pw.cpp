#include "source_pw/module_dfpt/dfpt_pw.h"

#include <cmath>
#include <gtest/gtest.h>
#include <limits>

TEST(DFPT_PW, LotoDirectionReachesResponseDataBeforeInitialization)
{
    ModuleDFPT::DFPT_PW dfpt;
    const double large = std::numeric_limits<double>::max();
    const double small = std::numeric_limits<double>::denorm_min();
    const double diagonal = 1.0 / std::sqrt(2.0);
    for (const double magnitude : {large, small})
    {
        const ModuleBase::Vector3<double> direction(0.0, -magnitude, magnitude);
        dfpt.set_loto_dir(direction);
        const auto normalized = dfpt.get_loto_dir();
        EXPECT_EQ(0.0, normalized.x);
        EXPECT_NEAR(-diagonal, normalized.y, 1.0e-15);
        EXPECT_NEAR(diagonal, normalized.z, 1.0e-15);
    }
}
