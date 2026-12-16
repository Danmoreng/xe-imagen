// SPDX-License-Identifier: Apache-2.0
#pragma once

// SHA-256 digests of the supported checkpoint and tokenizer revisions.
namespace xe2::imagegen::pins {
inline constexpr char anima_dit[] = "15e47432107d9786008f9f0e0825b84db65f5b1a83f9cb6bdae08bd612abc25e";
inline constexpr char anima_encoder[] = "cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba";
inline constexpr char anima_tokenizer[] = "6cd1badb7467cdab971403bbeb1945070ca385652385a2b6549f672b08089dfc";
inline constexpr char anima_vae[] = "a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f";
inline constexpr char flux2_vae[] = "868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3";
inline constexpr char flux3_dit[] = "847d8933548afd93df4af2cac2498e70891bf28d9dae06d695f536992e168fe2";
inline constexpr char flux3_encoder[] = "32de113cbf8282b02cbff0794b637b9d6676da09314a1db5a30bcea9bf4ee01c";
inline constexpr char gallery_embedding[] = "68bae29d62fb8c7d23e98d21fd4662753ddd636e6b62b8a70dfe059a9844f216";
inline constexpr char gallery_projector[] = "d2033b3cd0223cfb2e7a2b50dc80a664c78c816d375f5b017ec3ef80ee0bc766";
inline constexpr char ideogram_dit[] = "065b12b2ccd96cf7a79a89d8bb8bd932e7fd756b24ed249c980d1a712042d5af";
inline constexpr char ideogram_encoder[] = "8bfd0f6e12abf2d2d697ecc888e5e90b0d6741d6708f05799f53afa560452e8f";
inline constexpr char ideogram_format[] = "8630d5371e6931f94f21b8ca9f5e5b248fa00571354ae04f6408bfc1e32cd2fb";
inline constexpr char magic_adapter[] = "6619532aa6cd3ee869a5efeb7f808b35fbdf48c0e96e52bcba24fdcedf2670c0";
inline constexpr char magic_prompts[] = "67143fee2a4cf7bbd2936c00887ebe9d6857af0941cf5da1a7f012e8be23c334";
inline constexpr char merges[] = "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5";
inline constexpr char tokenizer_config[] = "49292bd4a58a43382bf01311bc3ed7a151a7f16fe07d155e900ea1af281555db";
inline constexpr char veladraft_200k[] = "574e565acb99fd65c090ed488c716cfafb578b46184d2d1b4e63b139ce7b0b85";
inline constexpr char veladraft_v031[] = "b8cf0cc1f5394ddf55dbb097b8e3149bdf2a511930e51ec1eec483411110c661";
inline constexpr char vocab[] = "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910";
} // namespace xe2::imagegen::pins
