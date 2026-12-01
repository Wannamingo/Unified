/* SPDX-License-Identifier: MIT */
#ifndef MALI_NIR_MIRROR_OFFSET_H
#define MALI_NIR_MIRROR_OFFSET_H

#include "nir_builder.h"

static inline bool
mali_has_mirrored_offset(const nir_tex_instr *tex)
{
   if ((tex->op != nir_texop_tex && tex->op != nir_texop_txb &&
        tex->op != nir_texop_txl && tex->op != nir_texop_txd) ||
       (tex->sampler_dim != GLSL_SAMPLER_DIM_1D && tex->sampler_dim != GLSL_SAMPLER_DIM_2D &&
        tex->sampler_dim != GLSL_SAMPLER_DIM_3D))
      return false;

   const int offset = nir_tex_instr_src_index(tex, nir_tex_src_offset);
   const int coord = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   return offset >= 0 && coord >= 0 && tex->src[offset].src.ssa->bit_size == 32 &&
          tex->src[coord].src.ssa->bit_size == 32;
}

static inline nir_def *
mali_mirrored_offset_explicit_lod(nir_tex_instr *tex)
{
   nir_def *lod = nir_get_tex_src(tex, nir_tex_src_lod);
   return tex->op == nir_texop_txl && lod && lod->bit_size == 32 ? lod : NULL;
}

/* Some GPUs lose whole image-width steps from oversized mirrored offsets.
 * Retain a signed in-range remainder and carry the removed steps' parity
 * in the normalized coordinate. */
static inline void
mali_lower_mirrored_offset(nir_builder *b, nir_tex_instr *tex,
                           nir_def *sampler_words, nir_def *levels, nir_def *size,
                           nir_def *lod, nir_def *texture_limits)
{
   const int offset_idx = nir_tex_instr_src_index(tex, nir_tex_src_offset);
   const int coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   nir_def *offset = tex->src[offset_idx].src.ssa;
   nir_def *coord = tex->src[coord_idx].src.ssa;

   /* The v7, v9 and v11 sampler descriptors share these hardware enumerants. */
   const unsigned mirrored_repeat = 12;
   const unsigned mipmap_none = 1;
   nir_def *wraps = nir_channel(b, sampler_words, 0);
   nir_def *known_level = nir_ieq_imm(b, levels, 1);
   nir_def *level = nir_imm_int(b, 0);

   /* Texture views with one level and exact integral explicit LODs have
    * one sampled extent. */
   if (lod) {
      nir_def *bounded = nir_fclamp(b, lod, nir_imm_float(b, 0), nir_imm_float(b, 15));
      nir_def *candidate = nir_f2u32(b, bounded);
      nir_def *limits = nir_channel(b, sampler_words, 1);
      nir_def *min_lod = nir_ubitfield_extract_imm(b, limits, 0, 13);
      nir_def *max_lod = nir_ubitfield_extract_imm(b, limits, 16, 13);
      nir_def *bias = nir_iand_imm(b, nir_channel(b, sampler_words, 2), 0xffff);
      nir_def *view_min = nir_iand_imm(b, texture_limits, 0x1fff);
      nir_def *unclamped = nir_iand(b, nir_ult(b, candidate, levels),
                                   nir_uge(b, max_lod, nir_ishl_imm(b, candidate, 8)));
      nir_def *zero_min_and_bias = nir_ieq_imm(b, nir_ior(b, nir_ior(b, min_lod, view_min), bias), 0);
      nir_def *mipmapped = nir_ine_imm(b, nir_ushr_imm(b, wraps, 30), mipmap_none);
      nir_def *exact = nir_iand(b, nir_feq(b, lod, nir_u2f32(b, candidate)),
                               nir_iand(b, mipmapped, nir_iand(b, unclamped, zero_min_and_bias)));
      level = nir_bcsel(b, exact, candidate, level);
      known_level = nir_ior(b, known_level, exact);
   }

   nir_def *projector = nir_get_tex_src(tex, nir_tex_src_projector);
   nir_def *phase_step = projector ? nir_f2f32(b, projector) : nir_imm_float(b, 1.0f);
   const bool implicit_lod = tex->op == nir_texop_tex || tex->op == nir_texop_txb;
   const bool uniform_phase = !implicit_lod ||
      (!tex->texture_non_uniform && !tex->sampler_non_uniform &&
       nir_src_is_const(tex->src[offset_idx].src));
   const unsigned wrap_shift[] = {16, 12, 8};
   nir_def *small_offsets[3];
   assert(offset->num_components <= ARRAY_SIZE(small_offsets));
   for (unsigned i = 0; i < offset->num_components; ++i) {
      nir_def *delta = nir_channel(b, offset, i);
      small_offsets[i] = delta;
      if (nir_scalar_is_zero(nir_get_scalar(offset, i)))
         continue;

      nir_def *base_extent = nir_channel(b, size, i);
      nir_def *extent = nir_umax(b, nir_ushr(b, base_extent, level), nir_imm_int(b, 1));
      nir_def *mode = nir_ubitfield_extract_imm(b, wraps, wrap_shift[i], 4);
      nir_def *mirror = nir_ieq_imm(b, mode, mirrored_repeat);
      nir_def *abs_delta = nir_iabs(b, delta);
      nir_def *large = nir_uge(b, abs_delta, extent);
      nir_def *adjust = nir_iand(b, known_level, nir_iand(b, mirror, large));
      nir_def *steps = nir_idiv(b, delta, extent);
      nir_def *remainder = nir_isub(b, delta, nir_imul(b, steps, extent));
      small_offsets[i] = nir_bcsel(b, adjust, remainder, delta);

      nir_def *odd = nir_ine_imm(b, nir_iand_imm(b, steps, 1), 0);
      nir_def *shift_phase = nir_iand(b, adjust, odd);
      if (uniform_phase) {
         /* For a power-of-two extent, each mip uses one bit of the
          * absolute offset as the parity of the discarded steps. If all
          * those bits are set, a single phase shift works for every mip.
          * Extent one always addresses the sole texel. Keep the hardware
          * offset and mip selection so filtering and gradients still apply. */
         nir_def *is_pot = nir_ieq_imm(b, nir_iand(b, base_extent,
                                                 nir_iadd_imm(b, base_extent, -1)), 0);
         nir_def *last = nir_umin(b, nir_iadd_imm(b, levels, -1), nir_imm_int(b, 31));
         nir_def *smallest = nir_umax(b, nir_ushr(b, base_extent, last), nir_imm_int(b, 2));
         nir_def *high_bits = nir_iadd_imm(b, nir_ishl_imm(b, base_extent, 1), -1);
         nir_def *low_bits = nir_iadd_imm(b, smallest, -1);
         nir_def *phase_bits = nir_iand(b, high_bits, nir_inot(b, low_bits));
         nir_def *all_odd = nir_iand(b, nir_ine_imm(b, phase_bits, 0),
                                    nir_ieq(b, nir_iand(b, abs_delta, phase_bits), phase_bits));
         nir_def *common_phase = nir_iand(b, nir_inot(b, known_level),
                                         nir_iand(b, mirror, nir_iand(b, is_pot, all_odd)));
         shift_phase = nir_ior(b, shift_phase, common_phase);
      }
      nir_def *old_coord = nir_channel(b, coord, i);
      nir_def *new_coord = nir_bcsel(b, shift_phase,
                                    nir_fadd(b, old_coord, phase_step), old_coord);
      coord = nir_vector_insert_imm(b, coord, new_coord, i);
   }

   nir_src_rewrite(&tex->src[coord_idx].src, coord);
   nir_src_rewrite(&tex->src[offset_idx].src, nir_vec(b, small_offsets, offset->num_components));
}

#endif
