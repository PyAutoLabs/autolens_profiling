import numpy as np, autofit as af, autolens as al
TRUTH=dict(einstein_radius=1.2,ell_comps=(0.08,-0.05),centre=(0.0,0.0)); SHEAR=(0.03,-0.02)
def source():
    s=al.lp.Sersic
    return al.Galaxy(redshift=1.0,
        a=s(centre=(0.06,0.10),ell_comps=(0.15,0.1),intensity=1.2,effective_radius=0.12,sersic_index=1.5),
        b=s(centre=(-0.12,0.02),ell_comps=(0.0,0.2),intensity=1.0,effective_radius=0.05,sersic_index=1.0))
def dataset():
    grid=al.Grid2D.uniform(shape_native=(60,60),pixel_scales=0.1,over_sample_size=8)
    psf=al.Convolver.from_gaussian(shape_native=(11,11),sigma=0.075,pixel_scales=0.1,normalize=True)
    lens=al.Galaxy(redshift=0.5,mass=al.mp.Isothermal(**TRUTH),shear=al.mp.ExternalShear(gamma_1=SHEAR[0],gamma_2=SHEAR[1]))
    tr=al.Tracer(galaxies=[lens,source()])
    sim=al.SimulatorImaging(exposure_time=300.0,psf=psf,background_sky_level=1.0,add_poisson_noise_to_data=True,noise_seed=1)
    d=sim.via_tracer_from(tracer=tr,grid=grid)
    mask=al.Mask2D.circular(shape_native=d.shape_native,pixel_scales=0.1,radius=2.2)
    d=d.apply_mask(mask=mask).apply_over_sampling(over_sample_size_pixelization=2)
    clean=tr.image_2d_from(grid=d.grids.lp) if False else tr.blurred_image_2d_from(grid=d.grids.lp,psf=d.psf,blurring_grid=d.grids.blurring)
    return d,clean
def model(smooth,free_reg=True,mesh=20):
    kw=dict(smooth_counts=True) if smooth else {}
    reg=af.Model(al.reg.Adapt,**kw)
    reg.inner_coefficient=af.LogUniformPrior(1e-3,1e2); reg.outer_coefficient=af.LogUniformPrior(1e-3,1e2); reg.signal_scale=af.UniformPrior(0.0,1.0)
    mass=af.Model(al.mp.Isothermal); mass.centre=(0.0,0.0)
    mass.einstein_radius=af.UniformPrior(1.1,1.3); mass.ell_comps.ell_comps_0=af.UniformPrior(-0.05,0.2); mass.ell_comps.ell_comps_1=af.UniformPrior(-0.2,0.1)
    sh=af.Model(al.mp.ExternalShear); sh.gamma_1=af.UniformPrior(-0.05,0.1); sh.gamma_2=af.UniformPrior(-0.1,0.05)
    pix=af.Model(al.Pixelization,mesh=al.mesh.RectangularRTUAdaptImage(shape=(mesh,mesh)),regularization=reg)
    return af.Collection(galaxies=af.Collection(lens=af.Model(al.Galaxy,redshift=0.5,mass=mass,shear=sh),source=af.Model(al.Galaxy,redshift=1.0,pixelization=pix)))
def analysis():
    d,clean=dataset()
    ai=al.AdaptImages(galaxy_name_image_dict={"('galaxies', 'source')":clean})
    return al.AnalysisImaging(dataset=d,adapt_images=ai,use_jax=True)
