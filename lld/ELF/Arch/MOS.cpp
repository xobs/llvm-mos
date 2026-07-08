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

// Return the overlay index of the output section containing the given symbol,
// or -1 if the symbol is not in an overlay.
static int getOverlayIndex(const Ctx &ctx, const Symbol &s) {
  OutputSection *os = s.getOutputSection();
  if (!os || !os->inOverlay)
    return -1;
  return os->overlayIndex;
}

// Return the overlay index of the output section containing the given address,
// or -1 if not in an overlay.
static int getCallerOverlayIndex(const Ctx &ctx,
                                 ArrayRef<OutputSection *> outputSections,
                                 uint64_t addr) {
  for (OutputSection *os : outputSections) {
    if (!os->inOverlay)
      continue;
    if (addr >= os->addr && addr < os->addr + os->size)
      return os->overlayIndex;
  }
  return -1;
}

bool MOS::needsThunk(RelExpr expr, RelType type, const InputFile *file,
                     uint64_t branchAddr, const Symbol &s,
                     int64_t a) const {
  // Only generate thunks for 16-bit address relocations (JSR/JMP operands
  // and function pointer loads).
  if (type != R_MOS_ADDR16 && type != R_MOS_ADDR16_LO &&
      type != R_MOS_ADDR16_HI)
    return false;

  int targetIdx = getOverlayIndex(ctx, s);
  // Target is not in an overlay — no thunk needed.
  if (targetIdx < 0)
    return false;

  // Find the caller's overlay index from branchAddr.
  int callerIdx = -1;
  for (OutputSection *os : ctx.outputSections) {
    if (branchAddr >= os->addr && branchAddr < os->addr + os->size) {
      if (os->inOverlay)
        callerIdx = os->overlayIndex;
      break;
    }
  }

  // Same overlay section — no thunk needed.
  if (callerIdx == targetIdx)
    return false;

  // Caller is not in an overlay (e.g. ROML) calling overlay bank 0:
  // bank 0 is the default runtime bank and is always active, so no thunk.
  if (callerIdx < 0 && targetIdx == 0)
    return false;

  // Cross-bank call or non-overlay → non-default bank: needs a thunk.
  return true;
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
    write16le(loc, static_cast<unsigned short>(val));
    break;
  case R_MOS_ADDR16_LO:
    *loc = static_cast<unsigned char>(val);
    break;
  case R_MOS_ADDR16_HI:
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
