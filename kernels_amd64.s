#include "textflag.h"

// func dotQ4(scales, blocks *byte, xq *int8, xs *float32, fix *int32, groups int) float32
// A group's 32 weights are unsigned nibbles (q+8), so VPMADDUBSW takes them all at once; the +8
// it leaves in, 8*sum(x), is fix[g], taken off lane 0 before the group's scale is applied.
TEXT ·dotQ4(SB), NOSPLIT, $0-52
	MOVQ scales+0(FP), SI
	MOVQ blocks+8(FP), DI
	MOVQ xq+16(FP), DX
	MOVQ xs+24(FP), CX
	MOVQ fix+32(FP), R8
	MOVQ groups+40(FP), BX
	MOVL $0x0f0f0f0f, AX
	VMOVD AX, X1
	VPBROADCASTD X1, Y1
	MOVL $0x00010001, AX
	VMOVD AX, X2
	VPBROADCASTD X2, Y2
	VXORPS Y0, Y0, Y0
	XORQ R9, R9
q4loop:
	CMPQ R9, BX
	JGE  q4done
	VMOVDQU (DI), X3
	VPSRLW $4, X3, X4
	VINSERTI128 $1, X4, Y3, Y3
	VPAND Y1, Y3, Y3
	VPMADDUBSW (DX), Y3, Y3
	VPMADDWD Y2, Y3, Y3
	VMOVD (R8)(R9*4), X6
	VPSUBD Y6, Y3, Y3
	VCVTDQ2PS Y3, Y3
	VMOVSS (SI)(R9*4), X5
	VMULSS (CX)(R9*4), X5, X5
	VBROADCASTSS X5, Y5
	VFMADD231PS Y5, Y3, Y0
	PREFETCHT0 1024(DI)
	ADDQ $16, DI
	ADDQ $32, DX
	INCQ R9
	JMP  q4loop
q4done:
	VEXTRACTF128 $1, Y0, X1
	VADDPS X1, X0, X0
	VHADDPS X0, X0, X0
	VHADDPS X0, X0, X0
	VMOVSS X0, ret+48(FP)
	VZEROUPPER
	RET

// func dot8(a, b *float32, n int) float32  (n a multiple of 8)
// Four sums, as one would wait on its own latency at every step.
TEXT ·dot8(SB), NOSPLIT, $0-28
	MOVQ a+0(FP), SI
	MOVQ b+8(FP), DI
	MOVQ n+16(FP), BX
	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	VXORPS Y2, Y2, Y2
	VXORPS Y3, Y3, Y3
	SUBQ $32, BX
	JLT  dtail
dloop:
	VMOVUPS (SI), Y4
	VMOVUPS 32(SI), Y5
	VMOVUPS 64(SI), Y6
	VMOVUPS 96(SI), Y7
	VFMADD231PS (DI), Y4, Y0
	VFMADD231PS 32(DI), Y5, Y1
	VFMADD231PS 64(DI), Y6, Y2
	VFMADD231PS 96(DI), Y7, Y3
	ADDQ $128, SI
	ADDQ $128, DI
	SUBQ $32, BX
	JGE  dloop
dtail:
	ADDQ $32, BX
dtail8:
	JLE  ddone
	VMOVUPS (SI), Y4
	VFMADD231PS (DI), Y4, Y0
	ADDQ $32, SI
	ADDQ $32, DI
	SUBQ $8, BX
	JMP  dtail8
ddone:
	VADDPS Y1, Y0, Y0
	VADDPS Y3, Y2, Y2
	VADDPS Y2, Y0, Y0
	VEXTRACTF128 $1, Y0, X1
	VADDPS X1, X0, X0
	VHADDPS X0, X0, X0
	VHADDPS X0, X0, X0
	VMOVSS X0, ret+24(FP)
	VZEROUPPER
	RET

// func dotBF8(a *byte, b *float32, n int) float32  (n a multiple of 8; a is bf16, an f32's top half)
TEXT ·dotBF8(SB), NOSPLIT, $0-28
	MOVQ a+0(FP), SI
	MOVQ b+8(FP), DI
	MOVQ n+16(FP), BX
	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	VXORPS Y2, Y2, Y2
	VXORPS Y3, Y3, Y3
	SUBQ $32, BX
	JLT  btail
bloop:
	VPMOVZXWD (SI), Y4
	VPMOVZXWD 16(SI), Y5
	VPMOVZXWD 32(SI), Y6
	VPMOVZXWD 48(SI), Y7
	VPSLLD $16, Y4, Y4
	VPSLLD $16, Y5, Y5
	VPSLLD $16, Y6, Y6
	VPSLLD $16, Y7, Y7
	VFMADD231PS (DI), Y4, Y0
	VFMADD231PS 32(DI), Y5, Y1
	VFMADD231PS 64(DI), Y6, Y2
	VFMADD231PS 96(DI), Y7, Y3
	ADDQ $64, SI
	ADDQ $128, DI
	SUBQ $32, BX
	JGE  bloop
btail:
	ADDQ $32, BX
btail8:
	JLE  bdone
	VPMOVZXWD (SI), Y4
	VPSLLD $16, Y4, Y4
	VFMADD231PS (DI), Y4, Y0
	ADDQ $16, SI
	ADDQ $32, DI
	SUBQ $8, BX
	JMP  btail8
bdone:
	VADDPS Y1, Y0, Y0
	VADDPS Y3, Y2, Y2
	VADDPS Y2, Y0, Y0
	VEXTRACTF128 $1, Y0, X1
	VADDPS X1, X0, X0
	VHADDPS X0, X0, X0
	VHADDPS X0, X0, X0
	VMOVSS X0, ret+24(FP)
	VZEROUPPER
	RET

// func mul8(dst, a, b *float32, k float32, n int)  (n a multiple of 8)
TEXT ·mul8(SB), NOSPLIT, $0-40
	MOVQ dst+0(FP), DI
	MOVQ a+8(FP), SI
	MOVQ b+16(FP), DX
	VBROADCASTSS k+24(FP), Y2
	MOVQ n+32(FP), BX
	XORQ R9, R9
mloop:
	CMPQ R9, BX
	JGE  mdone
	VMOVUPS (SI)(R9*4), Y1
	VMULPS (DX)(R9*4), Y1, Y1
	VMULPS Y2, Y1, Y1
	VMOVUPS Y1, (DI)(R9*4)
	ADDQ $8, R9
	JMP  mloop
mdone:
	VZEROUPPER
	RET

// func muladd8(dst, a, b *float32, k float32, n int)  (n a multiple of 8)
TEXT ·muladd8(SB), NOSPLIT, $0-40
	MOVQ dst+0(FP), DI
	MOVQ a+8(FP), SI
	MOVQ b+16(FP), DX
	VBROADCASTSS k+24(FP), Y2
	MOVQ n+32(FP), BX
	XORQ R9, R9
maloop:
	CMPQ R9, BX
	JGE  madone
	VMULPS (SI)(R9*4), Y2, Y1
	VMOVUPS (DI)(R9*4), Y0
	VFMADD231PS (DX)(R9*4), Y1, Y0
	VMOVUPS Y0, (DI)(R9*4)
	ADDQ $8, R9
	JMP  maloop
madone:
	VZEROUPPER
	RET

// func state8(s, x, acc *float32, a, b, c float32, n int)  (n a multiple of 8)
// s = a*s + b*x; acc += c*s.
TEXT ·state8(SB), NOSPLIT, $0-48
	MOVQ s+0(FP), DI
	MOVQ x+8(FP), SI
	MOVQ acc+16(FP), DX
	VBROADCASTSS a+24(FP), Y2
	VBROADCASTSS b+28(FP), Y3
	VBROADCASTSS c+32(FP), Y4
	MOVQ n+40(FP), BX
	XORQ R9, R9
stloop:
	CMPQ R9, BX
	JGE  stdone
	VMULPS (DI)(R9*4), Y2, Y0
	VFMADD231PS (SI)(R9*4), Y3, Y0
	VMOVUPS Y0, (DI)(R9*4)
	VMOVUPS (DX)(R9*4), Y1
	VFMADD231PS Y0, Y4, Y1
	VMOVUPS Y1, (DX)(R9*4)
	ADDQ $8, R9
	JMP  stloop
stdone:
	VZEROUPPER
	RET

// func sumRows32(sum *[32]float32, rows, k *float32, n int)
// sum += k[i] * row i, for n rows of 32.
TEXT ·sumRows32(SB), NOSPLIT, $0-32
	MOVQ sum+0(FP), DI
	MOVQ rows+8(FP), SI
	MOVQ k+16(FP), DX
	MOVQ n+24(FP), BX
	VMOVUPS (DI), Y0
	VMOVUPS 32(DI), Y1
	VMOVUPS 64(DI), Y2
	VMOVUPS 96(DI), Y3
rloop:
	SUBQ $1, BX
	JLT  rdone
	VBROADCASTSS (DX), Y4
	VFMADD231PS (SI), Y4, Y0
	VFMADD231PS 32(SI), Y4, Y1
	VFMADD231PS 64(SI), Y4, Y2
	VFMADD231PS 96(SI), Y4, Y3
	ADDQ $128, SI
	ADDQ $4, DX
	JMP  rloop
rdone:
	VMOVUPS Y0, (DI)
	VMOVUPS Y1, 32(DI)
	VMOVUPS Y2, 64(DI)
	VMOVUPS Y3, 96(DI)
	VZEROUPPER
	RET

DATA lanes<>+0(SB)/8, $0x0000000400000000
DATA lanes<>+8(SB)/8, $0x0000000500000001
DATA lanes<>+16(SB)/8, $0x0000000600000002
DATA lanes<>+24(SB)/8, $0x0000000700000003
GLOBL lanes<>(SB), RODATA|NOPTR, $32

// func quant32(q *int8, x *float32) (big float32, sum int32)
// big is the largest magnitude of 32 values, q their codes round(x*127/big), sum the codes' sum.
TEXT ·quant32(SB), NOSPLIT, $0-24
	MOVQ q+0(FP), DI
	MOVQ x+8(FP), SI
	VMOVUPS (SI), Y0
	VMOVUPS 32(SI), Y1
	VMOVUPS 64(SI), Y2
	VMOVUPS 96(SI), Y3
	VPCMPEQD Y15, Y15, Y15
	VPSRLD $1, Y15, Y15
	VANDPS Y15, Y0, Y4
	VANDPS Y15, Y1, Y5
	VANDPS Y15, Y2, Y6
	VANDPS Y15, Y3, Y7
	VMAXPS Y5, Y4, Y4
	VMAXPS Y7, Y6, Y6
	VMAXPS Y6, Y4, Y4
	VEXTRACTF128 $1, Y4, X5
	VMAXPS X5, X4, X4
	VPERMILPS $0x4e, X4, X5
	VMAXPS X5, X4, X4
	VPERMILPS $0xb1, X4, X5
	VMAXPS X5, X4, X4
	VMOVSS X4, big+16(FP)
	VXORPS Y8, Y8, Y8
	VUCOMISS X8, X4
	JEQ  zero
	MOVL $0x42fe0000, AX // 127
	VMOVD AX, X7
	VDIVSS X4, X7, X7
	VBROADCASTSS X7, Y7
	VMULPS Y7, Y0, Y0
	VMULPS Y7, Y1, Y1
	VMULPS Y7, Y2, Y2
	VMULPS Y7, Y3, Y3
	VCVTPS2DQ Y0, Y0
	VCVTPS2DQ Y1, Y1
	VCVTPS2DQ Y2, Y2
	VCVTPS2DQ Y3, Y3
	VPADDD Y1, Y0, Y4
	VPADDD Y3, Y2, Y5
	VPADDD Y5, Y4, Y8
	VPACKSSDW Y1, Y0, Y0
	VPACKSSDW Y3, Y2, Y2
	VPACKSSWB Y2, Y0, Y0
	VMOVDQU lanes<>(SB), Y6
	VPERMD Y0, Y6, Y0
	JMP  store
zero:
	VXORPS Y0, Y0, Y0
store:
	VMOVDQU Y0, (DI)
	VEXTRACTI128 $1, Y8, X5
	VPADDD X5, X8, X8
	VPHADDD X8, X8, X8
	VPHADDD X8, X8, X8
	VMOVD X8, AX
	MOVL AX, sum+20(FP)
	VZEROUPPER
	RET

// func axpy8(dst, x *float32, k float32, n int)  (n a multiple of 8)
TEXT ·axpy8(SB), NOSPLIT, $0-32
	MOVQ dst+0(FP), DI
	MOVQ x+8(FP), SI
	VBROADCASTSS k+16(FP), Y2
	MOVQ n+24(FP), BX
	XORQ R9, R9
aloop:
	CMPQ R9, BX
	JGE  adone
	VMOVUPS (DI)(R9*4), Y1
	VFMADD231PS (SI)(R9*4), Y2, Y1
	VMOVUPS Y1, (DI)(R9*4)
	ADDQ $8, R9
	JMP  aloop
adone:
	VZEROUPPER
	RET

// EXPCONST loads what EXP needs. EXP sets Y2 to exp(Y0) by the constants in expConst, which SI points at. It spoils Y0, Y1 and Y3.
#define EXPCONST \
	VBROADCASTSS 0(SI), Y8 \
	VBROADCASTSS 4(SI), Y9 \
	VBROADCASTSS 8(SI), Y10 \
	VBROADCASTSS 12(SI), Y11 \
	VBROADCASTSS 16(SI), Y12 \
	VBROADCASTSS 40(SI), Y13

#define EXP \
	VMAXPS Y8, Y0, Y0 \
	VMINPS Y9, Y0, Y0 \
	VMULPS Y10, Y0, Y1 \
	VROUNDPS $0, Y1, Y1 \
	VFMADD231PS Y11, Y1, Y0 \
	VFMADD231PS Y12, Y1, Y0 \
	VBROADCASTSS 20(SI), Y2 \
	VBROADCASTSS 24(SI), Y3 \
	VFMADD213PS Y3, Y0, Y2 \
	VBROADCASTSS 28(SI), Y3 \
	VFMADD213PS Y3, Y0, Y2 \
	VBROADCASTSS 32(SI), Y3 \
	VFMADD213PS Y3, Y0, Y2 \
	VBROADCASTSS 36(SI), Y3 \
	VFMADD213PS Y3, Y0, Y2 \
	VFMADD213PS Y13, Y0, Y2 \
	VFMADD213PS Y13, Y0, Y2 \
	VCVTPS2DQ Y1, Y1 \
	VPSLLD $23, Y1, Y1 \
	VPADDD Y1, Y2, Y2

// func sigmoid8(x *float32, c *[14]float32, n int)  (n a multiple of 8)
// x = 1/(1+exp(-x)).
TEXT ·sigmoid8(SB), NOSPLIT, $0-24
	MOVQ x+0(FP), DI
	MOVQ c+8(FP), SI
	MOVQ n+16(FP), BX
	EXPCONST
	VXORPS Y15, Y15, Y15
	XORQ R9, R9
sloop:
	CMPQ R9, BX
	JGE  sdone
	VSUBPS (DI)(R9*4), Y15, Y0
	EXP
	VADDPS Y13, Y2, Y2
	VDIVPS Y2, Y13, Y2
	VMOVUPS Y2, (DI)(R9*4)
	ADDQ $8, R9
	JMP  sloop
sdone:
	VZEROUPPER
	RET

// func exp8(x *float32, c *[14]float32, n int)  (n a multiple of 8)
TEXT ·exp8(SB), NOSPLIT, $0-24
	MOVQ x+0(FP), DI
	MOVQ c+8(FP), SI
	MOVQ n+16(FP), BX
	EXPCONST
	XORQ R9, R9
eloop:
	CMPQ R9, BX
	JGE  edone
	VMOVUPS (DI)(R9*4), Y0
	EXP
	VMOVUPS Y2, (DI)(R9*4)
	ADDQ $8, R9
	JMP  eloop
edone:
	VZEROUPPER
	RET

// func look16(dst *float32, codes *byte, table *[16]float32, n int)  (n bytes, a multiple of 16, make 2n floats)
// A byte's low half comes first. VPERMPS looks up by a code's low 3 bits in both halves of the table, and its 4th bit picks one.
#define LOOK(at) \
	VPERMPS Y0, Y6, Y7 \
	VPERMPS Y1, Y6, Y8 \
	VPSLLD $28, Y6, Y6 \
	VBLENDVPS Y6, Y8, Y7, Y7 \
	VMOVUPS Y7, at(DI)

TEXT ·look16(SB), NOSPLIT, $0-32
	MOVQ dst+0(FP), DI
	MOVQ codes+8(FP), SI
	MOVQ table+16(FP), DX
	MOVQ n+24(FP), BX
	VMOVUPS (DX), Y0
	VMOVUPS 32(DX), Y1
	MOVL $0x0f0f0f0f, AX
	VMOVD AX, X9
	VPBROADCASTD X9, X9
lkloop:
	SUBQ $16, BX
	JLT  lkdone
	VMOVDQU (SI), X2
	VPSRLW $4, X2, X3
	VPAND X9, X2, X2
	VPAND X9, X3, X3
	VPUNPCKLBW X3, X2, X4
	VPUNPCKHBW X3, X2, X5
	VPMOVZXBD X4, Y6
	LOOK(0)
	VPSRLDQ $8, X4, X4
	VPMOVZXBD X4, Y6
	LOOK(32)
	VPMOVZXBD X5, Y6
	LOOK(64)
	VPSRLDQ $8, X5, X5
	VPMOVZXBD X5, Y6
	LOOK(96)
	ADDQ $16, SI
	ADDQ $128, DI
	JMP  lkloop
lkdone:
	VZEROUPPER
	RET

// func dot4x3(w *float32, wide int, x *float32, apart int, n int, y *[12]float32)  (n a multiple of 8)
// y[3*i+j] = row i of w times row j of x. The rows are wide and apart floats from one to the next.
TEXT ·dot4x3(SB), NOSPLIT, $0-48
	MOVQ w+0(FP), SI
	MOVQ wide+8(FP), R8
	MOVQ x+16(FP), DI
	MOVQ apart+24(FP), R9
	MOVQ n+32(FP), BX
	MOVQ y+40(FP), DX
	SHLQ $2, R8
	SHLQ $2, R9
	LEAQ (SI)(R8*2), R10
	LEAQ (DI)(R9*2), R11
	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	VXORPS Y2, Y2, Y2
	VXORPS Y3, Y3, Y3
	VXORPS Y4, Y4, Y4
	VXORPS Y5, Y5, Y5
	VXORPS Y6, Y6, Y6
	VXORPS Y7, Y7, Y7
	VXORPS Y8, Y8, Y8
	VXORPS Y9, Y9, Y9
	VXORPS Y10, Y10, Y10
	VXORPS Y11, Y11, Y11
d43loop:
	VMOVUPS (DI), Y12
	VMOVUPS (DI)(R9*1), Y13
	VMOVUPS (R11), Y14
	VMOVUPS (SI), Y15
	VFMADD231PS Y12, Y15, Y0
	VFMADD231PS Y13, Y15, Y1
	VFMADD231PS Y14, Y15, Y2
	VMOVUPS (SI)(R8*1), Y15
	VFMADD231PS Y12, Y15, Y3
	VFMADD231PS Y13, Y15, Y4
	VFMADD231PS Y14, Y15, Y5
	VMOVUPS (R10), Y15
	VFMADD231PS Y12, Y15, Y6
	VFMADD231PS Y13, Y15, Y7
	VFMADD231PS Y14, Y15, Y8
	VMOVUPS (R10)(R8*1), Y15
	VFMADD231PS Y12, Y15, Y9
	VFMADD231PS Y13, Y15, Y10
	VFMADD231PS Y14, Y15, Y11
	ADDQ $32, SI
	ADDQ $32, DI
	ADDQ $32, R10
	ADDQ $32, R11
	SUBQ $8, BX
	JG   d43loop
	// Four sums at a time.
	VHADDPS Y1, Y0, Y0
	VHADDPS Y3, Y2, Y2
	VHADDPS Y2, Y0, Y0
	VEXTRACTF128 $1, Y0, X12
	VADDPS X12, X0, X0
	VMOVUPS X0, (DX)
	VHADDPS Y5, Y4, Y4
	VHADDPS Y7, Y6, Y6
	VHADDPS Y6, Y4, Y4
	VEXTRACTF128 $1, Y4, X12
	VADDPS X12, X4, X4
	VMOVUPS X4, 16(DX)
	VHADDPS Y9, Y8, Y8
	VHADDPS Y11, Y10, Y10
	VHADDPS Y10, Y8, Y8
	VEXTRACTF128 $1, Y8, X12
	VADDPS X12, X8, X8
	VMOVUPS X8, 32(DX)
	VZEROUPPER
	RET

// func seekRow8(a *seekRow)
// For every window i of count runs: e = before[i/run] + (xs[i]-x)^2 + (ys[i]-y)^2, and where that is below least[i], it goes there and top to
// drops[i]. run is a multiple of 8.
TEXT ·seekRow8(SB), NOSPLIT, $0-8
	MOVQ a+0(FP), AX
	MOVQ 0(AX), SI
	MOVQ 8(AX), DI
	MOVQ 16(AX), R8
	MOVQ 24(AX), R9
	MOVQ 32(AX), R10
	MOVQ 40(AX), R11
	MOVQ 48(AX), R12
	VBROADCASTSS 56(AX), Y0
	VBROADCASTSS 60(AX), Y1
	VPBROADCASTW 64(AX), X2
sknext:
	VBROADCASTSS (R8), Y3
	ADDQ $4, R8
	MOVQ R11, BX
skloop:
	VMOVUPS (SI), Y4
	VSUBPS Y0, Y4, Y4
	VMOVUPS (DI), Y5
	VSUBPS Y1, Y5, Y5
	VMOVAPS Y3, Y6
	VFMADD231PS Y4, Y4, Y6
	VFMADD231PS Y5, Y5, Y6
	VMOVUPS (R9), Y7
	VCMPPS $1, Y7, Y6, Y8
	VMINPS Y7, Y6, Y7
	VMOVUPS Y7, (R9)
	VEXTRACTI128 $1, Y8, X9
	VPACKSSDW X9, X8, X8
	VMOVDQU (R10), X9
	VPBLENDVB X8, X2, X9, X9
	VMOVDQU X9, (R10)
	ADDQ $32, SI
	ADDQ $32, DI
	ADDQ $32, R9
	ADDQ $16, R10
	SUBQ $8, BX
	JG   skloop
	DECQ R12
	JG   sknext
	VZEROUPPER
	RET
