typedef float float32x4_t __attribute__((vector_size(16)));
static inline float32x4_t vdupq_n_f32(float x){ float32x4_t r={x,x,x,x}; return r; }
static inline float32x4_t vld1q_f32(const float*p){ float32x4_t r; __builtin_memcpy(&r,p,16); return r; }
static inline void vst1q_f32(float*p,float32x4_t v){ __builtin_memcpy(p,&v,16); }
static inline float32x4_t vmlaq_n_f32(float32x4_t a,float32x4_t b,float c){ return a+b*c; }
/* ---- partie entiere (noyau int8) ---- */
#include <stdint.h>
#include <string.h>
typedef int8_t int8x8_t __attribute__((vector_size(8)));
typedef int16_t int16x4_t __attribute__((vector_size(8)));
typedef int16_t int16x8_t __attribute__((vector_size(16)));
typedef int32_t int32x4_t __attribute__((vector_size(16)));
typedef int32_t int32x2_t __attribute__((vector_size(8)));
static inline int8x8_t vld1_s8(const int8_t*p){ int8x8_t r; memcpy(&r,p,8); return r; }
static inline void vst1_s8(int8_t*p,int8x8_t v){ memcpy(p,&v,8); }
static inline int16x8_t vmovl_s8(int8x8_t a){ return __builtin_convertvector(a,int16x8_t); }
static inline int16x4_t vget_low_s16(int16x8_t a){ int16x4_t r; memcpy(&r,&a,8); return r; }
static inline int16x4_t vget_high_s16(int16x8_t a){ int16x4_t r; memcpy(&r,(char*)&a+8,8); return r; }
#define vmlal_lane_s16(a,b,v,l) ((a) + __builtin_convertvector((b),int32x4_t) * (int32_t)((v)[l]))
static inline int32x2_t vdup_n_s32(int32_t x){ int32x2_t r={x,x}; return r; }
static inline int8x8_t vreinterpret_s8_s32(int32x2_t a){ int8x8_t r; memcpy(&r,&a,8); return r; }
static inline int32x4_t vdupq_n_s32(int32_t x){ int32x4_t r={x,x,x,x}; return r; }
static inline float32x4_t vcvtq_f32_s32(int32x4_t a){ return __builtin_convertvector(a,float32x4_t); }
static inline int32x4_t vcvtq_s32_f32(float32x4_t a){ return __builtin_convertvector(a,int32x4_t); }
static inline float32x4_t vmulq_f32(float32x4_t a,float32x4_t b){ return a*b; }
static inline float32x4_t vaddq_f32(float32x4_t a,float32x4_t b){ return a+b; }
static inline float32x4_t vsubq_f32(float32x4_t a,float32x4_t b){ return a-b; }
static inline int32x4_t vminq_s32(int32x4_t a,int32x4_t b){ int32x4_t r; for(int i=0;i<4;i++) r[i]=a[i]<b[i]?a[i]:b[i]; return r; }
static inline int32x4_t vmaxq_s32(int32x4_t a,int32x4_t b){ int32x4_t r; for(int i=0;i<4;i++) r[i]=a[i]>b[i]?a[i]:b[i]; return r; }
static inline int16x4_t vmovn_s32(int32x4_t a){ return __builtin_convertvector(a,int16x4_t); }
static inline int16x8_t vcombine_s16(int16x4_t a,int16x4_t b){ int16x8_t r; memcpy(&r,&a,8); memcpy((char*)&r+8,&b,8); return r; }
static inline int8x8_t vmovn_s16(int16x8_t a){ return __builtin_convertvector(a,int8x8_t); }
/* ---- racine carree inverse (estimation 8 bits comme le materiel, puis iterations de Newton) ---- */
static inline float32x4_t vrsqrteq_f32(float32x4_t a){ float32x4_t r; for(int i=0;i<4;i++){ float y=1.0f/__builtin_sqrtf(a[i]); uint32_t u; memcpy(&u,&y,4); u&=~0x7FFFu; memcpy(&y,&u,4); r[i]=y; } return r; }
static inline float32x4_t vrsqrtsq_f32(float32x4_t a,float32x4_t b){ return (3.0f-a*b)*0.5f; }
/* ---- noyau 8 bits : produits 8x8 -> 16 bits, somme par paires dans des cases de 32 bits ---- */
static inline int16x4_t vld1_dup_s16(const int16_t*p){ int16_t v; memcpy(&v,p,2); int16x4_t r={v,v,v,v}; return r; }
static inline int8x8_t vreinterpret_s8_s16(int16x4_t a){ int8x8_t r; memcpy(&r,&a,8); return r; }
static inline int16x8_t vmull_s8(int8x8_t a,int8x8_t b){ return __builtin_convertvector(a,int16x8_t)*__builtin_convertvector(b,int16x8_t); }
static inline int16x8_t vmlal_s8(int16x8_t a,int8x8_t b,int8x8_t c){ return a+__builtin_convertvector(b,int16x8_t)*__builtin_convertvector(c,int16x8_t); }
static inline int32x4_t vpadalq_s16(int32x4_t a,int16x8_t b){ int32x4_t r={0,0,0,0}; for(int i=0;i<4;i++) r[i]=a[i]+(int32_t)b[2*i]+(int32_t)b[2*i+1]; return r; }
/* ---- produit par un element d'un vecteur (GDN) ---- */
typedef float float32x2_t __attribute__((vector_size(8)));
static inline float32x2_t vget_low_f32(float32x4_t a){ float32x2_t r; memcpy(&r,&a,8); return r; }
static inline float32x2_t vget_high_f32(float32x4_t a){ float32x2_t r; memcpy(&r,(char*)&a+8,8); return r; }
#define vmlaq_lane_f32(a,b,v,l) ((a)+(b)*(float)((v)[l]))
