#pragma once

#include "kernel_operator.h"

template <typename T>
__aicore__ inline void EplbCopyGm2Ub(const AscendC::LocalTensor<T>& dst, const AscendC::GlobalTensor<T>& src,
                                     uint32_t n)
{
    if (n == 0) {
        return;
    }
    AscendC::DataCopyExtParams p{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
    AscendC::DataCopyPadExtParams<T> pad{false, 0, 0, 0};
    AscendC::DataCopyPad(dst, src, p, pad);
}

template <typename T>
__aicore__ inline void EplbCopyUb2Gm(const AscendC::GlobalTensor<T>& dst, const AscendC::LocalTensor<T>& src,
                                     uint32_t n)
{
    if (n == 0) {
        return;
    }
    AscendC::DataCopyExtParams p{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
    AscendC::DataCopyPad(dst, src, p);
}

__aicore__ inline void EplbCopyU8Gm2Ub(const AscendC::LocalTensor<uint8_t>& dst,
                                       const AscendC::GlobalTensor<uint8_t>& src, uint32_t nBytes)
{
    if (nBytes == 0) {
        return;
    }
    AscendC::DataCopyExtParams p{1, nBytes, 0, 0, 0};
    AscendC::DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
    AscendC::DataCopyPad(dst, src, p, pad);
}

__aicore__ inline void EplbCopyU8Ub2Gm(const AscendC::GlobalTensor<uint8_t>& dst,
                                       const AscendC::LocalTensor<uint8_t>& src, uint32_t nBytes)
{
    if (nBytes == 0) {
        return;
    }
    AscendC::DataCopyExtParams p{1, nBytes, 0, 0, 0};
    AscendC::DataCopyPad(dst, src, p);
}
