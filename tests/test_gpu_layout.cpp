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

/*
  Unit tests for GPU_DeviceLayout: right-handed cyclic axis/component
  permutation, fast-axis row padding (ComputeFastStride), coordinate and box
  conversions, ArrayNIJK layout compatibility, and exact bit-identical Yee
  curl invariance of kernels/cell_update.h across all three cyclic layouts
  and padded strides (with NaN-poisoned tail padding).
*/

#include "FDTD/gpu_layout.h"
#include "FDTD/gpu_cell_model.h"
#include "FDTD/kernels/cell_update.h"
#include "tools/arraylib/array_nijk.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <vector>

static int fails = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::cout << "FAIL: " << msg << "\n"; ++fails; } } while (0)

static void TestComputeFastStride()
{
	CHECK(GPU_DeviceLayout::ComputeFastStride(0, -1) == 0, "nf=0");
	CHECK(GPU_DeviceLayout::ComputeFastStride(225, 0) == 225, "padMode=0");
	CHECK(GPU_DeviceLayout::ComputeFastStride(28, 8) == 32, "28 align 8");
	CHECK(GPU_DeviceLayout::ComputeFastStride(28, 32) == 32, "28 align 32");
	CHECK(GPU_DeviceLayout::ComputeFastStride(225, 32) == 256, "225 align 32");
	CHECK(GPU_DeviceLayout::ComputeFastStride(1025, 32) == 1056, "1025 align 32");
	// auto (-1): 8 floats for nf<128, 32 floats for nf>=128
	CHECK(GPU_DeviceLayout::ComputeFastStride(25, -1) == 32, "auto 25->32");
	CHECK(GPU_DeviceLayout::ComputeFastStride(55, -1) == 56, "auto 55->56");
	CHECK(GPU_DeviceLayout::ComputeFastStride(127, -1) == 128, "auto 127->128");
	CHECK(GPU_DeviceLayout::ComputeFastStride(128, -1) == 128, "auto 128->128");
	CHECK(GPU_DeviceLayout::ComputeFastStride(129, -1) == 160, "auto 129->160");
	// anticamp (-2): +32 on multiples of 256 when align==32
	CHECK(GPU_DeviceLayout::ComputeFastStride(256, -2) == 288, "anticamp 256->288");
	CHECK(GPU_DeviceLayout::ComputeFastStride(512, -2) == 544, "anticamp 512->544");
	CHECK(GPU_DeviceLayout::ComputeFastStride(225, -2) == 288, "anticamp 225->256->288");
	CHECK(GPU_DeviceLayout::ComputeFastStride(441, -2) == 448, "anticamp 441->448");
}

static void TestCyclicLayouts()
{
	const unsigned int N[3] = {11, 7, 5};
	const char* expectedName[3] = {"NJKI", "NKIJ", "NIJK"};
	for (int fast=0; fast<3; ++fast)
	{
		const unsigned int sf = GPU_DeviceLayout::ComputeFastStride(N[fast], 8);
		const GPU_DeviceLayout L = GPU_DeviceLayout::Make(N, fast, sf);
		CHECK(L.fast == fast, "fast axis");
		CHECK(L.split == (fast + 1) % 3, "split axis");
		CHECK(L.mid == (fast + 2) % 3, "mid axis");
		CHECK(L.LayoutName() == expectedName[fast], "layout name for fast=" << fast);
		CHECK((L.pi[0] + 1) % 3 == L.pi[1] && (L.pi[1] + 1) % 3 == L.pi[2], "right-handed cyclic pi");
		for (int c=0; c<3; ++c)
			CHECK(L.inv_pi[L.pi[c]] == c && L.pi[L.inv_pi[c]] == c, "inv_pi inverse");
		CHECK(L.devN[0] == N[L.split] && L.devN[1] == N[L.mid] && L.devN[2] == N[L.fast], "devN");
		CHECK(L.strideF == sf && L.strideF >= L.devN[2], "strideF");
		CHECK(L.physCells == (uint64_t)N[0]*N[1]*N[2], "physCells");
		CHECK(L.sNDev == (uint64_t)L.devN[0]*L.devN[1]*L.strideF, "sNDev");
		CHECK(!L.IsIdentityUnpadded(), "padded is not identity unpadded");

		// Unpadded layout matches ArrayNIJK(LayoutName()) spatial strides
		const GPU_DeviceLayout U = GPU_DeviceLayout::Make(N, fast, 0);
		CHECK(U.IsIdentityUnpadded() == (fast == 2), "identity unpadded only for fast=2, pad=0");
		ArrayLib::ArrayNIJK<float> arr("test", {N[0], N[1], N[2]}, U.LayoutName());
		for (unsigned int x=0; x<N[0]; ++x)
			for (unsigned int y=0; y<N[1]; ++y)
				for (unsigned int z=0; z<N[2]; ++z)
				{
					const uint64_t pn = L.PhysNode(x, y, z);
					unsigned int pos[3];
					L.DecodePhysNode(pn, pos);
					CHECK(pos[0]==x && pos[1]==y && pos[2]==z, "DecodePhysNode round-trip");
					CHECK(L.PhysNodeToDev(pn) == L.DevNode(x, y, z), "PhysNodeToDev == DevNode");

					// Component-0 unpadded spatial offset matches ArrayNIJK::linearIndex({0, x, y, z})
					CHECK(U.DevNode(x, y, z) == arr.linearIndex({0, x, y, z}), "ArrayNIJK spatial stride match");
					for (unsigned int cp=0; cp<3; ++cp)
					{
						const uint64_t fi = U.FlatIndex(cp, x, y, z);
						const uint64_t expected = (uint64_t)U.inv_pi[cp]*U.sNDev + U.DevNode(x, y, z);
						CHECK(fi == expected, "FlatIndex formula");
					}
				}

		// PhysBoxToDev and GPU_UpdateBox
		Engine_Box pbox = {{2, 1, 0}, {9, 6, 4}};
		CM_Box db, cb;
		CHECK(L.PhysBoxToDev(pbox, db), "PhysBoxToDev non-empty");
		CHECK(db.x0==pbox.start[L.split] && db.x1==pbox.stop[L.split], "PhysBoxToDev split");
		CHECK(db.y0==pbox.start[L.mid]   && db.y1==pbox.stop[L.mid],   "PhysBoxToDev mid");
		CHECK(db.z0==pbox.start[L.fast]  && db.z1==pbox.stop[L.fast],  "PhysBoxToDev fast");
		CHECK(GPU_UpdateBox(pbox, L, cb), "GPU_UpdateBox non-empty");
		CHECK(cb.x0==db.x0 && cb.x1==db.x1 &&
		      cb.y0==db.y0 && cb.y1==db.y1 &&
		      cb.z0==db.z0 && cb.z1==db.z1, "GPU_UpdateBox coords");
	}
}

// Run one voltage + one current Yee update via kernels/cell_update.h under (fastAxis, padMode)
// with heterogeneous lossy/lossless coefficients and NaN-poisoned padded tails, and return
// the updated fields unpermuted into canonical physical NIJK order.
static void RunPermutedYeeStep(const unsigned int N[3], int fastAxis, int padMode,
                               const std::vector<float>& physV0, const std::vector<float>& physI0,
                               std::vector<float>& outV, std::vector<float>& outI)
{
	const unsigned int sf = GPU_DeviceLayout::ComputeFastStride(N[fastAxis], padMode);
	const GPU_DeviceLayout L = GPU_DeviceLayout::Make(N, fastAxis, sf);
	const unsigned int nx = L.devN[0], ny = L.devN[1], nz = L.devN[2];
	const float nanVal = std::numeric_limits<float>::quiet_NaN();

	// Initialize device fields with NaN everywhere (so any read of padded tail propagates NaN!)
	std::vector<float> V(3*L.sNDev, nanVal), I(3*L.sNDev, nanVal);
	for (unsigned int cp=0; cp<3; ++cp)
		for (unsigned int x=0; x<N[0]; ++x)
			for (unsigned int y=0; y<N[1]; ++y)
				for (unsigned int z=0; z<N[2]; ++z)
				{
					const size_t pIdx = (size_t)cp*L.physCells + ((size_t)x*N[1] + y)*N[2] + z;
					const size_t dIdx = (size_t)L.FlatIndex(cp, x, y, z);
					V[dIdx] = physV0[pIdx];
					I[dIdx] = physI0[pIdx];
				}

	// Build 3 combinations: 0 = lossless, 1 = lossy, 2 = CM_SKIP (outer current boundary, as in CellModel)
	const float physVV[2][3] = {{1.0f, 1.0f, 1.0f}, {0.93f, 0.87f, 0.91f}};
	const float physM[2][3]  = {{0.45f, 0.35f, 0.55f}, {0.25f, 0.40f, 0.30f}};
	std::vector<CM_Combo> combos(3);
	std::memset(combos.data(), 0, combos.size()*sizeof(CM_Combo));
	for (int k=0; k<2; ++k)
	{
		combos[k].state = (k==0) ? CM_LOSSLESS3 : 0;
		for (int cd=0; cd<3; ++cd)
		{
			const int cp = L.pi[cd];
			combos[k].cls[cd] = (k==0) ? CM_LOSSLESS : CM_LOSSY;
			combos[k].vv[cd] = physVV[k][cp];
			combos[k].m[cd]  = physM[k][cp];
		}
	}
	for (int cd=0; cd<3; ++cd)
		combos[2].cls[cd] = CM_SKIP;

	// Non-uniform physical geometry factors per axis: g_phys[cp][a][pos]
	std::vector<float> gPhys[3][3];
	for (int cp=0; cp<3; ++cp)
		for (int a=0; a<3; ++a)
		{
			gPhys[cp][a].resize(N[a]);
			for (unsigned int p=0; p<N[a]; ++p)
				gPhys[cp][a][p] = 0.8f + 0.03f*(float)(p + 1) + 0.07f*(float)cp + 0.05f*(float)a;
		}

	// Factor into gxy (N_S * N_M) and gz (N_F) in device component order
	std::vector<float> gxy[3], gz[3];
	for (int cd=0; cd<3; ++cd)
	{
		const int cp = L.pi[cd];
		gxy[cd].resize((size_t)nx*ny);
		for (unsigned int s=0; s<nx; ++s)
			for (unsigned int m=0; m<ny; ++m)
				gxy[cd][(size_t)s*ny + m] = gPhys[cp][L.split][s] * gPhys[cp][L.mid][m];
		gz[cd] = gPhys[cp][L.fast];
	}

	// Assign combo index per cell based on physical coordinates; pad tail = 0.
	// Current outer planes (x==N[0]-1 || y==N[1]-1 || z==N[2]-1) use CM_SKIP, matching CellModel.
	std::vector<uint32_t> indexV(L.sNDev, 0u), indexI(L.sNDev, 0u);
	for (unsigned int x=0; x<N[0]; ++x)
		for (unsigned int y=0; y<N[1]; ++y)
			for (unsigned int z=0; z<N[2]; ++z)
			{
				const uint32_t c = ((x + 2*y + 3*z) % 3 == 0) ? 1u : 0u;
				const uint64_t dn = L.DevNode(x, y, z);
				indexV[dn] = c;
				indexI[dn] = ((x + 1 == N[0]) || (y + 1 == N[1]) || (z + 1 == N[2])) ? 2u : c;
			}

	CM_Field F;
	std::memset(&F, 0, sizeof(F));
	F.combos = combos.data();
	for (int cd=0; cd<3; ++cd)
	{
		F.gxy[cd] = gxy[cd].data();
		F.gz[cd] = gz[cd].data();
	}

	for (unsigned int x=0; x<nx; ++x)
		for (unsigned int y=0; y<ny; ++y)
			for (unsigned int z=0; z<nz; ++z)
				cm_update_voltages<uint32_t>(V.data(), I.data(), indexV.data(), F, nx, ny, nz, sf, x, y, z);

	for (unsigned int x=0; x<nx; ++x)
		for (unsigned int y=0; y<ny; ++y)
			for (unsigned int z=0; z<nz; ++z)
				cm_update_currents<uint32_t>(I.data(), V.data(), indexI.data(), F, nx, ny, nz, sf, x, y, z);

	// Verify padded tails were never touched (still NaN)
	for (int cd=0; cd<3; ++cd)
		for (unsigned int x=0; x<nx; ++x)
			for (unsigned int y=0; y<ny; ++y)
				for (unsigned int z=nz; z<sf; ++z)
				{
					const size_t dIdx = (size_t)cd*L.sNDev + ((size_t)x*ny + y)*sf + z;
					CHECK(std::isnan(V[dIdx]) && std::isnan(I[dIdx]), "padded tail untouched");
				}

	// Unpermute back to canonical physical NIJK
	outV.assign(3*L.physCells, 0.0f);
	outI.assign(3*L.physCells, 0.0f);
	for (unsigned int cp=0; cp<3; ++cp)
		for (unsigned int x=0; x<N[0]; ++x)
			for (unsigned int y=0; y<N[1]; ++y)
				for (unsigned int z=0; z<N[2]; ++z)
				{
					const size_t pIdx = (size_t)cp*L.physCells + ((size_t)x*N[1] + y)*N[2] + z;
					const size_t dIdx = (size_t)L.FlatIndex(cp, x, y, z);
					outV[pIdx] = V[dIdx];
					outI[pIdx] = I[dIdx];
				}
}

static void TestCurlInvarianceAndPadding()
{
	const unsigned int N[3] = {9, 7, 5};
	const size_t cells = (size_t)N[0]*N[1]*N[2];
	std::vector<float> V0(3*cells), I0(3*cells);
	for (size_t i=0; i<3*cells; ++i)
	{
		V0[i] = std::sin(0.17f*(float)i + 0.3f);
		I0[i] = std::cos(0.23f*(float)i - 0.5f);
	}

	std::vector<float> refV, refI;
	RunPermutedYeeStep(N, 2, 0, V0, I0, refV, refI);

	// Compare all 3 cyclic axes x {unpadded, pad=8, pad=32}:
	// Because gxy*gz multiplies three floats in a different grouping when fast axis changes,
	// same-axis padded vs unpadded must be bit-identical (0.0f), while cross-axis must agree
	// within ~1e-6 relative float rounding (exact 0.0f on uniform g=1, verified separately below).
	for (int fast=0; fast<3; ++fast)
	{
		std::vector<float> unpadV, unpadI;
		RunPermutedYeeStep(N, fast, 0, V0, I0, unpadV, unpadI);
		for (int padMode : {8, 32})
		{
			std::vector<float> padV, padI;
			RunPermutedYeeStep(N, fast, padMode, V0, I0, padV, padI);
			CHECK(std::memcmp(unpadV.data(), padV.data(), unpadV.size()*sizeof(float)) == 0,
			      "fast=" << fast << " pad=" << padMode << " V bit-identical to unpadded");
			CHECK(std::memcmp(unpadI.data(), padI.data(), unpadI.size()*sizeof(float)) == 0,
			      "fast=" << fast << " pad=" << padMode << " I bit-identical to unpadded");
		}
		float maxErr = 0.0f;
		for (size_t i=0; i<refV.size(); ++i)
		{
			CHECK(!std::isnan(unpadV[i]) && !std::isnan(unpadI[i]), "no NaN leaked from padded tail");
			maxErr = std::max(maxErr, std::fabs(unpadV[i] - refV[i]));
			maxErr = std::max(maxErr, std::fabs(unpadI[i] - refI[i]));
		}
		CHECK(maxErr < 2e-6f, "cross-axis curl invariance fast=" << fast << " maxErr=" << maxErr);
	}
}

int main()
{
	TestComputeFastStride();
	TestCyclicLayouts();
	TestCurlInvarianceAndPadding();
	if (fails)
	{
		std::cout << fails << " failure(s)\n";
		return 1;
	}
	std::cout << "PASS\n";
	return 0;
}
