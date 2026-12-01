#include "source_base/module_device/memory_op.h"
#include "source_psi/psi.h"

#include <array>
#include <complex>
#include <gtest/gtest.h>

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
