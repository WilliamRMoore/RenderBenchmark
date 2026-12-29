//go:build !goexperiment.simd || !amd64

package main

func (r *Renderer) clearBandImpl(bandIdx uint32) {
	r.clearBandScalar(bandIdx)
}

func transformMeshVertsImpl(mesh *MeshSoA, vp Mat4, clipX, clipY, clipZ, clipW []float32) {
	transformMeshVertsScalar(mesh, vp, clipX, clipY, clipZ, clipW)
}

func (r *Renderer) rasterizeTriImpl(
	tri *ScreenTri,
	mat *Material,
	hasAlbedo, hasNormal, alphaCut, hasEmiss bool,
	x0, y0, x1, y1 int32,
	rowB0, rowB1, step0X, step0Y, step1X, step1Y float32,
	useAniso bool,
) {
	if hasAlbedo && hasNormal && !alphaCut && !hasEmiss && r.LightCount <= 4 {
		r.rasterizeTriAlbedoNormalScalar(
			tri, mat,
			&r.curScene.Textures[mat.AlbedoTex],
			&r.curScene.Textures[mat.NormalTex],
			x0, y0, x1, y1, rowB0, rowB1, step0X, step0Y, step1X, step1Y, useAniso,
		)
		return
	}
	r.rasterizeTriGeneral(tri, mat, hasAlbedo, hasNormal, alphaCut, hasEmiss, x0, y0, x1, y1, rowB0, rowB1, step0X, step0Y, step1X, step1Y, useAniso)
}

func (r *Renderer) shadeVisQuadImpl(
	tri *ScreenTri, mat *Material, sc *Scene,
	qx, qy int32, mask uint32,
	useAniso, useNorm bool,
) {
	r.shadeVisQuadGo(tri, mat, sc, qx, qy, mask, useAniso, useNorm)
}

func (r *Renderer) fxaaBandImpl(bandIdx uint32) {
	r.fxaaBandScalar(bandIdx)
}
