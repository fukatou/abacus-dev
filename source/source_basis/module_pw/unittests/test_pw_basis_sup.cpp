#include "source_basis/module_pw/pw_basis_sup.h"

#include <gtest/gtest.h>
#include <vector>

namespace
{
class TestableSupBasis : public ModulePW::PW_Basis_Sup
{
  public:
    using PW_Basis_Sup::get_ig2isz_is2fftixy;
};

TEST(PWBasisSup, PreservesSmoothOrderAndAppendsLocalDenseWaves)
{
    ModulePW::PW_Basis smooth;
    smooth.nx = smooth.ny = smooth.nz = smooth.fftny = 4;
    smooth.npw = 4;
    smooth.is2fftixy = new int[2]{3, 12}; // (0,-1) and (-1,0)
    smooth.ig2isz = new int[4]{4, 3, 0, 7};

    TestableSupBasis dense;
    dense.nx = dense.ny = dense.nz = dense.fftny = 8;
    dense.fftnxy = 64;
    dense.fftnxyz = 512;
    dense.nst = 3;
    dense.nstnz = 24;
    dense.npw = 9;
    dense.poolrank = 1;
    dense.fftixy2ip = new int[dense.fftnxy]();
    dense.fftixy2ip[2] = dense.fftixy2ip[7] = dense.fftixy2ip[56] = 1;

    std::vector<int> bottom(dense.fftnxy, 0);
    std::vector<int> length(dense.fftnxy, 1);
    length[2] = 2;
    bottom[7] = -1;
    length[7] = 3;
    bottom[56] = -2;
    length[56] = 4;
    dense.get_ig2isz_is2fftixy(bottom.data(), length.data(), &smooth);

    const std::vector<int> expected_sticks = {2, 7, 56};
    const std::vector<int> expected_waves = {16, 15, 8, 23, 0, 1, 9, 22, 17};
    EXPECT_EQ(expected_sticks, std::vector<int>(dense.is2fftixy, dense.is2fftixy + dense.nst));
    EXPECT_EQ(expected_waves, std::vector<int>(dense.ig2isz, dense.ig2isz + dense.npw));
    EXPECT_EQ(5, dense.ng_xeq0);
}

TEST(PWBasisSup, KeepsAllSmoothWavesOnGammaReducedYGrid)
{
    ModulePW::PW_Basis smooth;
    smooth.nx = smooth.ny = smooth.nz = 4;
    smooth.fftny = 3;
    smooth.npw = 2;
    smooth.is2fftixy = new int[1]{10}; // (-1,1) on the reduced grid
    smooth.ig2isz = new int[2]{0, 3};

    TestableSupBasis dense;
    dense.nx = dense.ny = dense.nz = 8;
    dense.fftny = 5;
    dense.fftnxy = 40;
    dense.fftnxyz = 320;
    dense.xprime = false;
    dense.nst = 1;
    dense.nstnz = 8;
    dense.npw = 2;
    dense.fftixy2ip = new int[dense.fftnxy]();
    dense.poolrank = 1;
    dense.fftixy2ip[36] = 1;

    std::vector<int> bottom(dense.fftnxy, -1);
    std::vector<int> length(dense.fftnxy, 2);
    dense.get_ig2isz_is2fftixy(bottom.data(), length.data(), &smooth);

    EXPECT_EQ(36, dense.is2fftixy[0]);
    EXPECT_EQ(0, dense.ig2isz[0]);
    EXPECT_EQ(7, dense.ig2isz[1]);
    EXPECT_EQ(0, dense.ng_xeq0);
}
} // namespace
