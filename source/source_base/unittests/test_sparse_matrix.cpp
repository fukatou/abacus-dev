#include "source_base/module_out/sparse_matrix.h"
#include <gtest/gtest.h>

TEST(SparseMatrixReadCSR, KeepsLastValueForRepeatedAndUnorderedColumns)
{
    ModuleIO::SparseMatrix<double> matrix(3, 4);
    matrix.readCSR({4, 2, 5, 0, 7}, {3, 0, 3, 1, 2}, {0, 3, 3, 5});
    EXPECT_EQ(matrix.getNNZ(), 4);
    EXPECT_EQ(matrix(0, 0), 2);
    EXPECT_EQ(matrix(0, 3), 5);
    EXPECT_EQ(matrix(1, 0), 0);
    EXPECT_EQ(matrix(2, 1), 0);
    EXPECT_EQ(matrix(2, 2), 7);
}
