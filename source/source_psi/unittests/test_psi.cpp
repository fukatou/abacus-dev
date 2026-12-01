#include "source_base/module_device/memory_op.h"
#include "source_psi/psi.h"

#include <array>
#include <complex>
#include <gtest/gtest.h>

TEST(PsiBandPointer, ReadsBothLayoutsWithoutMovingTheCursor)
{
    std::array<double, 12> coefficients{};
    for (const bool k_first : {true, false})
    {
        psi::Psi<double> wave(coefficients.data(), 2, 3, 2, 2, k_first);
        wave.fix_kb(1, 1);
        const double* const initial = wave.get_pointer();
        for (int ik = 0; ik < 2; ++ik)
        {
            for (int ib = 0; ib < 3; ++ib)
            {
                const int index = k_first ? ik * 3 + ib : ib * 2 + ik;
                EXPECT_EQ(wave.get_band_pointer(ik, ib), coefficients.data() + 2 * index);
            }
        }
        EXPECT_EQ(wave.get_band_pointer(2, 1), coefficients.data());
        EXPECT_EQ(wave.get_band_pointer(1, 3), coefficients.data());
        EXPECT_EQ(wave.get_current_k(), 1);
        EXPECT_EQ(wave.get_current_b(), 1);
        EXPECT_EQ(wave.get_pointer(), initial);
    }
}

TEST(PsiBandPointer, EmptyStorageHasNoBandPointer)
{
    psi::Psi<double> no_bands(nullptr, 1, 0, 2, 2);
    EXPECT_EQ(no_bands.get_band_pointer(0, 0), nullptr);
    psi::Psi<double> no_kpoints(nullptr, 0, 1, 2, 2);
    EXPECT_EQ(no_kpoints.get_band_pointer(0, 0), nullptr);
}

#if defined(__CUDA) || defined(__ROCM)
TEST(PsiUpload, CopiesTheWholeBufferFromANonzeroBand)
{
    using Complex = std::complex<double>;
    using Gpu = base_device::DEVICE_GPU;
    std::array<Complex, 4> coefficients = {{Complex(1, -2), Complex(3, 4), Complex(-5, 6), Complex(7, -8)}};
    psi::Psi<Complex> host(coefficients.data(), 1, 2, 2, 2);
    host.fix_b(1);

    psi::Psi<Complex, Gpu> device(host);
    EXPECT_EQ(device.get_current_b(), 1);
    EXPECT_EQ(device.get_psi_bias(), 2u);

    device.fix_b(0);
    std::array<Complex, 4> result{};
    ASSERT_EQ(device.size(), result.size());
    base_device::memory::synchronize_memory_op<Complex, base_device::DEVICE_CPU, Gpu>()(
        result.data(), device.get_pointer(), result.size());
    EXPECT_EQ(result, coefficients);
}
#endif
