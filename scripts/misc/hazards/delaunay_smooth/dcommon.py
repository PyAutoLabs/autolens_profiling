import json, os
from gcommon import *

# Options of the mesh, e.g. MESH_OPTIONS='{"split_areas":"voronoi","outside_hull":"edge"}' (PyAutoArray#805).
OPTIONS = json.loads(os.environ.get('MESH_OPTIONS', '{}'))
LABEL = ''.join('+' + str(v) for v in OPTIONS.values())
GRID=None
def dbuild(meshname,smooth,n=400,sub=2,edge=30):
    e=d.apply_over_sampling(over_sample_size_pixelization=sub).apply_sparse_operator()
    im=al.image_mesh.Hilbert(pixels=n,weight_power=1.0,weight_floor=0.0)
    g=im.image_plane_mesh_grid_from(mask=e.mask,adapt_data=clean)
    g=al.image_mesh.append_with_circle_edge_points(image_plane_mesh_grid=g,centre=e.mask.mask_centre,radius=e.mask.circular_radius+e.mask.pixel_scale/2.0,n_points=edge)
    a=al.AnalysisImaging(dataset=e,adapt_images=al.AdaptImages(galaxy_name_image_dict={"('galaxies', 'source')":clean},galaxy_name_image_plane_mesh_grid_dict={"('galaxies', 'source')":g}),use_jax=True)
    m=model(smooth); M=getattr(al.mesh,meshname); m.galaxies.source.pixelization.mesh=M(pixels=g.shape[0],zeroed_pixels=edge,**OPTIONS)
    r=af.Model(al.reg.AdaptSplit,smooth_counts=smooth); o=m.galaxies.source.pixelization.regularization
    for k in('inner_coefficient','outer_coefficient','signal_scale'): setattr(r,k,getattr(o,k))
    m.galaxies.source.pixelization.regularization=r
    names=[p[-1] for p in m.paths]
    lo,hi=(np.array([float(x) for x in m.vector_from_unit_vector([q]*m.prior_count)]) for q in (0.0,1.0)); lg=np.array(['coefficient' in k for k in names])
    A=np.where(lg,np.log10(np.where(lg,lo,1)),lo); B=np.where(lg,np.log10(np.where(lg,hi,1)),hi)
    def phys(u):
        x=A+(B-A)*u; return jnp.where(lg,10.0**jnp.where(lg,x,0.0),x)
    def ll(u): return a.log_likelihood_function(m.instance_from_vector(vector=phys(u),xp=jnp))
    return ll,phys,names,(A,B,lg)
