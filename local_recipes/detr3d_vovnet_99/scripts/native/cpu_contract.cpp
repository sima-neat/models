#include "detr3d_cpu.h"
#include "detr3d_math.h"
#include <simaai/runtime/host_tasks.h>
#include <array>
#include <bit>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>

int main() {
  try {
    const std::array<std::uint32_t,12> patterns{0,0x80000000u,1,0x80000001u,
      0x007fffffu,0x00800000u,0x7f7fffffu,0xff7fffffu,0x7f800000u,
      0xff800000u,0x7fc01234u,0x7f801234u};
    for (const auto size:{1u,3u,4u,5u,17u,257u}) {
      for (const auto bits:patterns) for (std::size_t position=0;position<size;++position) {
        std::vector<float> source(size,1.f), destination(size);
        source[position]=std::bit_cast<float>(bits);
        const bool expected=std::isfinite(source[position]);
        if (detr3d::cpu::finite(source.data(),size)!=expected ||
            detr3d::cpu::copy_finite(destination.data(),source.data(),size)!=expected ||
            std::memcmp(source.data(),destination.data(),size*sizeof(float)))
          throw std::runtime_error("Finite/copy contract failed at SIMD boundary");
      }
    }
    std::array<detr3d::FloatTensor,4> samples;
    for (int l=0;l<4;++l) {
      samples[l]={{6,1,900,256},std::vector<float>(6*900*256)};
      for (std::size_t i=0;i<samples[l].values.size();++i)
        samples[l].values[i]=float(int((i*17+l*31)%1001)-500)/127.f;
      for (std::size_t i=0;i<patterns.size();++i)
        samples[l].values[256*11+i]=std::bit_cast<float>(patterns[i]);
    }
    detr3d::FloatTensor weights{{1,900,24},std::vector<float>(900*24)},
                        mask{{6,1,900,1},std::vector<float>(6*900)},
                        expected{{1,900,256},std::vector<float>(900*256)};
    for (std::size_t i=0;i<weights.values.size();++i) weights.values[i]=float(int(i%7)-3)/4096.f;
    for (std::size_t i=0;i<mask.values.size();++i) mask.values[i]=i%5 ? 1.f : 0.f;
    const auto clean=[](float v) {
      if (std::isnan(v)) return 0.f;
      if (std::isinf(v)) return std::copysign(std::numeric_limits<float>::max(),v);
      return v;
    };
    for (int camera=0;camera<6;++camera) for (int q=0;q<900;++q) for (int c=0;c<256;++c) {
      float sum=0;
      for (int l=0;l<4;++l) {
        const float w=weights.values[(q*6+camera)*4+l]*mask.values[camera*900+q];
        const float product=clean(samples[l].values[(camera*900+q)*256+c])*w;
        if (l==0) sum=product; else sum+=product;
      }
      expected.values[q*256+c]+=sum;
    }
    const std::array<const detr3d::FloatTensor*,4> pointers{&samples[0],&samples[1],&samples[2],&samples[3]};
    const auto actual=detr3d::math::reduce(pointers,weights,mask);
    if (std::memcmp(expected.values.data(),actual.values.data(),actual.values.size()*sizeof(float)))
      throw std::runtime_error("Attention reduction differs from independent ordered scalar reference");
    simaai::runtime::HostTaskService tasks(2);
    const auto parallel=detr3d::math::reduce(pointers,weights,mask,tasks.services());
    if (std::memcmp(expected.values.data(),parallel.values.data(),parallel.values.size()*sizeof(float)))
      throw std::runtime_error("Parallel reduction differs from ordered scalar reference");
    std::cout<<"PASS: finite/copy exceptional values and tails; ordered attention reduction byte-exact\n";
    return 0;
  } catch (const std::exception& error) { std::cerr<<error.what()<<'\n'; return 1; }
}
