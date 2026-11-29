/*
*	Copyright (C) 2026 Thorsten Liebig (Thorsten.Liebig@gmx.de)
*
*	This program is free software: you can redistribute it and/or modify
*	it under the terms of the GNU General Public License as published by
*	the Free Software Foundation, either version 3 of the License, or
*	(at your option) any later version.
*
*	This program is distributed in the hope that it will be useful,
*	but WITHOUT ANY WARRANTY; without even the implied warranty of
*	MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
*	GNU General Public License for more details.
*
*	You should have received a copy of the GNU General Public License
*	along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

#ifndef GPU_LAYOUT_H
#define GPU_LAYOUT_H

#include <algorithm>
#include <cstdint>
#include <string>
#include "engine_plan.h"
#include "kernels/cell_update.h"

//! Right-handed cyclic device axis permutation and fast-axis row padding for Engine_GPU
/*!
  Maps physical axes (x=0, y=1, z=2) to device axes (S=split/march, M=mid, F=fast/contiguous)
  via the unique right-handed cyclic shift delta = (F + 1) % 3:
    F = 2 (z): (S, M, F) = (x, y, z), layout "NIJK", device components (Ex, Ey, Ez)
    F = 0 (x): (S, M, F) = (y, z, x), layout "NJKI", device components (Ey, Ez, Ex)
    F = 1 (y): (S, M, F) = (z, x, y), layout "NKIJ", device components (Ez, Ex, Ey)

  Because the permutation is cyclic (det = +1) and applied identically to coordinates and field
  components, all Yee curl equations in kernels/cell_update.h, cm_fused, and cm_wf2 are
  algebraically invariant with zero kernel branching or extra template instantiations.

  All per-node device arrays (V, I, iv, ii, slot) share the padded fast-axis row stride
  strideF >= devN[2], so a single linear node index addresses every buffer.
  */
struct GPU_DeviceLayout
{
	int fast = 2;                     //!< physical axis on device fast dim (0..2)
	int split = 0;                    //!< physical axis on device slow/march dim = (fast+1)%3
	int mid = 1;                      //!< physical axis on device mid dim = (fast+2)%3
	int delta = 0;                    //!< cyclic shift = split: pi[c] = (c + delta) % 3
	int pi[3] = {0, 1, 2};            //!< device axis/component -> physical axis/component
	int inv_pi[3] = {0, 1, 2};        //!< physical axis/component -> device axis/component
	unsigned int physN[3] = {0, 0, 0};//!< physical mesh lines [x, y, z]
	unsigned int devN[3] = {0, 0, 0}; //!< device extents [N_S, N_M, N_F]
	unsigned int strideF = 0;         //!< padded fast-axis row stride (>= devN[2])
	uint64_t physCells = 0;           //!< physical nodes = physN[0]*physN[1]*physN[2]
	uint64_t sNDev = 0;               //!< padded device nodes per component = devN[0]*devN[1]*strideF
	uint64_t physStride[3] = {0, 0, 0}; //!< stride in device node space for physical axis 0, 1, 2

	//! Compute padded fast-axis stride for \a nf logical lines
	//! padMode: 0 = unpadded, >0 = explicit alignment in floats (e.g. 8, 16, 32),
	//!          -1 = auto (32 floats / 128 B for nf>=128, 8 floats / 32 B for nf<128),
	//!          -2 = auto + anti-partition-camping (+32 floats on multiples of 256)
	static unsigned int ComputeFastStride(unsigned int nf, int padMode)
	{
		if ((nf==0) || (padMode==0))
			return nf;
		const bool anticamp = (padMode == -2);
		const unsigned int align = (padMode > 0) ? (unsigned int)padMode
		                         : ((nf >= 128u) ? 32u : 8u);
		unsigned int s = ((nf + align - 1u) / align) * align;
		if (anticamp && (align == 32u) && (s >= 256u) && ((s & 255u) == 0u))
			s += 32u;
		return s;
	}

	static GPU_DeviceLayout Make(const unsigned int numLines[3], int fastAxis = 2, unsigned int fastStride = 0)
	{
		GPU_DeviceLayout L;
		L.fast = ((fastAxis >= 0) && (fastAxis < 3)) ? fastAxis : 2;
		L.split = (L.fast + 1) % 3;
		L.mid = (L.fast + 2) % 3;
		L.delta = L.split;
		L.pi[0] = L.split;
		L.pi[1] = L.mid;
		L.pi[2] = L.fast;
		for (int c=0; c<3; ++c)
			L.inv_pi[L.pi[c]] = c;
		for (int a=0; a<3; ++a)
			L.physN[a] = numLines[a];
		L.devN[0] = numLines[L.split];
		L.devN[1] = numLines[L.mid];
		L.devN[2] = numLines[L.fast];
		L.strideF = (fastStride > L.devN[2]) ? fastStride : L.devN[2];
		L.physCells = (uint64_t)numLines[0]*numLines[1]*numLines[2];
		L.sNDev = (uint64_t)L.devN[0]*L.devN[1]*L.strideF;
		L.physStride[L.fast]  = 1u;
		L.physStride[L.mid]   = L.strideF;
		L.physStride[L.split] = (uint64_t)L.devN[1]*L.strideF;
		return L;
	}

	//! Unpadded ArrayNIJK layout string matching (S, M, F) axis order ("NIJK", "NJKI", or "NKIJ")
	std::string LayoutName() const
	{
		static const char AXIS_LETTER[3] = {'I', 'J', 'K'};
		return std::string("N") + AXIS_LETTER[split] + AXIS_LETTER[mid] + AXIS_LETTER[fast];
	}

	//! Whether the device layout is identical to unpadded physical ArrayNIJK
	bool IsIdentityUnpadded() const
	{
		return (delta == 0) && (strideF == devN[2]);
	}

	//! Device node index (padded) of physical coordinates (x, y, z)
	inline uint64_t DevNode(unsigned int x, unsigned int y, unsigned int z) const
	{
		return (uint64_t)x*physStride[0] + (uint64_t)y*physStride[1] + (uint64_t)z*physStride[2];
	}

	//! Device node index (padded) of physical coordinates pos[3]
	inline uint64_t DevNode(const unsigned int pos[3]) const
	{
		return DevNode(pos[0], pos[1], pos[2]);
	}

	//! Device flat field index of physical component \a n_phys and physical coordinates (x, y, z)
	inline uint64_t FlatIndex(unsigned int n_phys, unsigned int x, unsigned int y, unsigned int z) const
	{
		return (uint64_t)inv_pi[n_phys]*sNDev + DevNode(x, y, z);
	}

	//! Unpadded physical node index (x*ny + y)*nz + z
	inline uint64_t PhysNode(unsigned int x, unsigned int y, unsigned int z) const
	{
		return ((uint64_t)x*physN[1] + y)*physN[2] + z;
	}

	//! Convert unpadded physical node index (x*ny + y)*nz + z to physical coordinates (x, y, z)
	inline void DecodePhysNode(uint64_t physNode, unsigned int pos[3]) const
	{
		const uint64_t nyz = (uint64_t)physN[1]*physN[2];
		pos[0] = (unsigned int)(physNode / nyz);
		pos[1] = (unsigned int)((physNode / physN[2]) % physN[1]);
		pos[2] = (unsigned int)(physNode % physN[2]);
	}

	//! Convert unpadded physical node index (x*ny + y)*nz + z to padded device node index
	inline uint64_t PhysNodeToDev(uint64_t physNode) const
	{
		unsigned int pos[3];
		DecodePhysNode(physNode, pos);
		return DevNode(pos);
	}

	//! Map a physical Engine_Box into a device CM_Box (clipped to devN); false if empty
	inline bool PhysBoxToDev(const Engine_Box& box, CM_Box& b) const
	{
		b.x0 = box.start[split];
		b.x1 = (std::min)(box.stop[split], devN[0]);
		b.y0 = box.start[mid];
		b.y1 = (std::min)(box.stop[mid], devN[1]);
		b.z0 = box.start[fast];
		b.z1 = (std::min)(box.stop[fast], devN[2]);
		return (b.x0 < b.x1) && (b.y0 < b.y1) && (b.z0 < b.z1);
	}
};

#endif // GPU_LAYOUT_H
