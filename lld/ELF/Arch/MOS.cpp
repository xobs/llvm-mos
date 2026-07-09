//===- MOS.cpp ------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "InputFiles.h"
#include "InputSection.h"
#include "OutputSections.h"
#include "Symbols.h"
#include "Target.h"
#include "lld/Common/ErrorHandler.h"
#include "llvm/BinaryFormat/ELF.h"
#include "llvm/BinaryFormat/MOSFlags.h"
#include "llvm/Object/ELF.h"
#include "llvm/Support/Endian.h"

using namespace llvm;
using namespace llvm::object;
using namespace llvm::support::endian;
using namespace llvm::ELF;

namespace lld {
namespace elf {

namespace {
class MOS final : public TargetInfo {
public:
  MOS(Ctx &ctx);
  uint32_t calcEFlags() const override;
  RelExpr getRelExpr(RelType type, const Symbol &s,
                     const uint8_t *loc) const override;
  bool needsThunk(RelExpr expr, RelType type, const InputFile *file,
                  uint64_t branchAddr, const Symbol &s,
                  int64_t a) const override;
  void relocate(uint8_t *loc, const Relocation &rel,
                uint64_t val) const override;
};
} // namespace

MOS::MOS(Ctx &ctx) : TargetInfo(ctx) {
  defaultMaxPageSize = 1;
  defaultCommonPageSize = 1;
  needsThunks = true;
}

static uint32_t getEFlags(InputFile *file) {
  return cast<ObjFile<ELF32LE>>(file)->getObj().getHeader().e_flags;
}

uint32_t MOS::calcEFlags() const {
  uint32_t outputFlags = 0;

  for (InputFile *f : ctx.objectFiles) {
    const uint32_t flags = getEFlags(f);
    if (!llvm::MOS::checkEFlagsCompatibility(flags, outputFlags)) {
      error("Input file '" + f->getName() +
            "' uses bad MOS "
            "feature combination from rest of output file.\n"
            "Input file: " +
            llvm::MOS::makeEFlagsString(flags) +
            "Output file: " + llvm::MOS::makeEFlagsString(outputFlags));
    }

    outputFlags |= flags;
  }

  return outputFlags;
}

RelExpr MOS::getRelExpr(RelType type, const Symbol &s,
                        const uint8_t *loc) const {
  switch (type) {
  case R_MOS_NONE:
    return R_NONE;
  case R_MOS_PCREL_8:
  case R_MOS_PCREL_16:
    return R_PC;
  default:
    return R_ABS;
  }
}

// Compute the bank number for an address within a banked overlay section.
// Returns -1 if the section has no bankSize (not auto-split) or the address
// is not in the section.
static int getBank(OutputSection *os, uint64_t addr) {
  if (!os || !os->inOverlay || os->bankSize == 0)
    return -1;
  if (addr < os->addr || addr >= os->addr + os->size)
    return -1;
  return (addr - os->addr) / os->bankSize;
}

// Find the banked overlay section containing addr, and return the bank number.
// Returns {nullptr, -1} if addr is not in any banked overlay.
static std::pair<OutputSection *, int>
findBankedSection(const Ctx &ctx, uint64_t addr) {
  for (OutputSection *os : ctx.outputSections) {
    int bank = getBank(os, addr);
    if (bank >= 0)
      return {os, bank};
  }
  return {nullptr, -1};
}

// Find the output section containing addr.  Returns nullptr if not found.
static OutputSection *findSection(const Ctx &ctx, uint64_t addr) {
  for (OutputSection *os : ctx.outputSections) {
    if (addr >= os->addr && addr < os->addr + os->size)
      return os;
  }
  return nullptr;
}

bool MOS::needsThunk(RelExpr expr, RelType type, const InputFile *file,
                     uint64_t branchAddr, const Symbol &s,
                     int64_t a) const {
  if (type != R_MOS_ADDR16 && type != R_MOS_ADDR16_LO &&
      type != R_MOS_ADDR16_HI && type != R_MOS_FK_DATA_4)
    return false;

  OutputSection *targetOS = s.getOutputSection();

  if (!targetOS || !targetOS->inOverlay || targetOS->bankSize == 0)
    return false;

  uint64_t targetVA = s.getVA(ctx, a);
  int targetBank = getBank(targetOS, targetVA);
  if (targetBank < 0)
    return false;

  // FK_DATA_4: embedded function pointers (e.g. vtables) can be called from
  // any bank context via indirect dispatch, so always route through a thunk.
  if (type == R_MOS_FK_DATA_4)
    return true;

  // A reference from a non-executable section (e.g. .rodata, .data) is a
  // stored pointer, not a JSR/JMP operand.  Such pointers may be loaded and
  // called indirectly (via __call_indir) from any bank context, so they must
  // always resolve to a thunk — even for bank-0 targets.
  OutputSection *srcOS = findSection(ctx, branchAddr);
  if (srcOS && !(srcOS->flags & llvm::ELF::SHF_EXECINSTR))
    return true;

  // ADDR16_LO / ADDR16_HI are used to load function/data pointer addresses
  // into registers.  The resulting pointer may be called later from any
  // bank context (e.g. passed as a callback to code in another bank), so
  // always route through a thunk — even for bank 0 targets from ROML.
  if (type == R_MOS_ADDR16_LO || type == R_MOS_ADDR16_HI)
    return true;

  // ADDR16 (direct JSR/JMP): only thunk if crossing banks.
  auto [callerOS, callerBank] = findBankedSection(ctx, branchAddr);

  if (callerOS == targetOS && callerBank == targetBank)
    return false;

  if (!callerOS && targetBank == 0)
    return false;

  return true;
}

// If val is a virtual address inside a banked overlay section whose VAs extend
// past 0xFFFF, remap it to the physical (in-bank) address so that the 16-bit
// relocation is correct.  Cross-bank references should already have been
// redirected to thunks by needsThunk(), so only same-bank (intra-bank)
// references reach here.
static uint64_t remapBankedAddr(const Ctx &ctx, uint64_t val) {
  for (OutputSection *os : ctx.outputSections) {
    if (!os->inOverlay || os->bankSize == 0)
      continue;
    if (val >= os->addr && val < os->addr + os->size) {
      uint64_t offset = val - os->addr;
      return os->addr + (offset % os->bankSize);
    }
  }
  return val;
}

// Note: The high two bytes of the 16-bit address space are often used for
// ancillary things like bank numbers, so these are not considered when checking
// validity of 16-bit or narrower addresses.
void MOS::relocate(uint8_t *loc, const Relocation &rel, uint64_t val) const {
  switch (rel.type) {
  case R_MOS_IMM8:
    checkIntUInt(ctx, loc, val, 8, rel);
    *loc = static_cast<unsigned char>(val);
    break;
  case R_MOS_IMM16:
    checkIntUInt(ctx, loc, val, 16, rel);
    write16le(loc, static_cast<unsigned short>(val));
    break;
  case R_MOS_PCREL_8:
    checkInt(ctx, loc, val - 1, 8, rel);
    // MOS's PC relative addressing is off by one from the standard LLVM PC
    // relative convention.
    *loc = static_cast<unsigned char>(val - 1);
    break;
  case R_MOS_PCREL_16:
    checkInt(ctx, loc, val - 2, 16, rel);
    // MOS's PC relative addressing is off by two from the standard LLVM PC
    // relative convention.
    write16le(loc, static_cast<unsigned short>(val - 2));
    break;
  case R_MOS_ADDR8:
    val = llvm::SignExtend64(val & 0xffff, 16);
    // The HuC6280's zero page is at 0x2000.
    if (ctx.arg.eflags & ELF::EF_MOS_ARCH_HUC6280)
      val -= 0x2000;
    checkIntUInt(ctx, loc, val, 8, rel);
    *loc = static_cast<unsigned char>(val);
    break;
  case R_MOS_ADDR13:
    checkInt(ctx, loc, val & 0xffff, 13, rel);
    write16le(loc, (read16le(loc) & ~0x1fff) | (val & 0x1fff));
    break;
  case R_MOS_ADDR16:
    val = remapBankedAddr(ctx, val);
    write16le(loc, static_cast<unsigned short>(val));
    break;
  case R_MOS_ADDR16_LO:
    val = remapBankedAddr(ctx, val);
    *loc = static_cast<unsigned char>(val);
    break;
  case R_MOS_ADDR16_HI:
    val = remapBankedAddr(ctx, val);
    *loc = static_cast<unsigned char>(val >> 8);
    break;
  case R_MOS_ADDR24:
    checkUInt(ctx, loc, val, 24, rel);
    write32le(loc, (read32le(loc) & ~0x00ffffff) | (val & 0x00ffffff));
    break;
  case R_MOS_ADDR24_SEGMENT:
    checkUInt(ctx, loc, val, 24, rel);
    write16le(loc, static_cast<unsigned short>(val));
    break;
  case R_MOS_ADDR24_SEGMENT_LO:
    checkUInt(ctx, loc, val, 24, rel);
    *loc = static_cast<unsigned char>(val);
    break;
  case R_MOS_ADDR24_SEGMENT_HI:
    checkUInt(ctx, loc, val, 24, rel);
    *loc = static_cast<unsigned char>(val >> 8);
    break;
  case R_MOS_ADDR24_BANK:
    checkUInt(ctx, loc, val, 24, rel);
    *loc = static_cast<unsigned char>(val >> 16);
    break;
  case R_MOS_FK_DATA_4:
    val = remapBankedAddr(ctx, val);
    write32le(loc, static_cast<unsigned long>(val));
    break;
  case R_MOS_FK_DATA_8:
    write64le(loc, static_cast<unsigned long long>(val));
    break;
  case R_MOS_ADDR_ASCIZ: {
    std::string valueStr = utostr(val);
    assert(valueStr.size() <= 8 && "R_MOS_ADDR_ASCIZ string too big!");
    std::copy(valueStr.begin(), valueStr.end(), loc);
    loc[valueStr.size()] = '\0';
    break;
  }
  default:
    error(getErrorLoc(ctx, loc) + "unrecognized relocation " + toStr(ctx, rel.type));
  }
}

void setMOSTargetInfo(Ctx &ctx) { ctx.target.reset(new MOS(ctx)); }

} // namespace elf
} // namespace lld
