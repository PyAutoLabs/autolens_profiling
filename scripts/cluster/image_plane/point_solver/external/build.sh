#!/bin/bash
# Build the external lens codes used by external/ext_*.py (2026-12-03), into $EXT only (see below).
#   bash external/build.sh [workdir]        (needs gcc, make, libgsl-dev, zlib, curl, git; ~10 min)
# Result: external/deps (cfitsio 4.5.0, wcslib 8.4, fftw 3.3.10), external/lenstool (Lenstool, git main at
# src/lenstool, liblenstool + Python wrapper), external/glafic/bin/glafic and external/pydeps/glafic (glafic2 2.1.15,
# Python module built against THIS python's headers, no libpython link), external/pydeps/lenstronomy (1.14.3, pip).
# The sources are cloned to external/src if missing. Builds run in [workdir] (default /tmp/psr_ext_build): on /mnt/c
# or NFS, git checkouts get timestamps that make automake want to re-run; the touch sequence below avoids it.
set -euo pipefail
# autolens_profiling: builds go to $PSR_EXT_DIR, default <repo>/output/point_solver/external (gitignored), where
# _paths.EXT_DIR and the ext_*.py adapters look for them. In the research project they went beside this script.
_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)"
EXT="${PSR_EXT_DIR:-$_REPO/output/point_solver/external}"
mkdir -p "$EXT"
W="${1:-/tmp/psr_ext_build}"
D="$EXT/deps"
PY="${PYTHON:-python}"
mkdir -p "$W" "$D" "$EXT/src" "$EXT/pydeps"
cd "$EXT/src"
[ -d lenstool ] || git clone --depth 1 https://git-cral.univ-lyon1.fr/lenstool/lenstool.git
[ -d glafic2 ] || git clone --depth 1 https://github.com/oguri/glafic2.git
git -C lenstool rev-parse HEAD > "$EXT/src/COMMITS.txt"; git -C glafic2 rev-parse HEAD >> "$EXT/src/COMMITS.txt"

cd "$W"
curl -sSL -o cfitsio.tgz https://heasarc.gsfc.nasa.gov/FTP/software/fitsio/c/cfitsio-4.5.0.tar.gz
curl -sSL -o wcslib.tbz2 https://www.atnf.csiro.au/computing/software/wcs/wcslib-releases/wcslib-8.4.tar.bz2
curl -sSL -o fftw.tgz https://www.fftw.org/fftw-3.3.10.tar.gz
rm -rf cf wc ff && mkdir cf wc ff
tar xzf cfitsio.tgz -C cf --strip-components=1
tar xjf wcslib.tbz2 -C wc --strip-components=1
tar xzf fftw.tgz -C ff --strip-components=1
(cd cf && ./configure --prefix="$D" --disable-curl && make -j4 && make install) > cf.log 2>&1
(cd ff && ./configure --prefix="$D" --enable-shared CFLAGS="-O2 -fPIC" && make -j4 && make install) > ff.log 2>&1
(cd wc && ./configure --prefix="$D" --without-pgplot --without-cfitsio --disable-fortran --disable-utils && make -j4 && make install) > wc.log 2>&1
WCSINC="$(ls -d "$D"/include/wcslib-* | head -1)"     # include/wcslib is a symlink that /mnt/c may not keep

rm -rf lenstool && cp -r "$EXT/src/lenstool" lenstool && cd lenstool
touch aclocal.m4; sleep 1; touch configure; find . -name Makefile.in -exec touch {} +; find . -name config.h.in -exec touch {} +
PKG_CONFIG_PATH="$D/lib/pkgconfig" ./configure --prefix="$EXT/lenstool" \
    --with-cfitsio-include-path="$D/include" --with-cfitsio-lib-path="$D/lib" \
    --with-wcslib-include-path="$WCSINC" --with-wcslib-lib-path="$D/lib" \
    WCS_CFLAGS="-I$WCSINC" WCS_LIBS="-L$D/lib -lwcs" > ../lt_conf.log 2>&1
sleep 1; touch config.status; find . -name Makefile -exec touch {} +
make -j4 > ../lt_make.log 2>&1 && make install > ../lt_inst.log 2>&1
rm -rf "$EXT/pydeps/lenstool" && cp -r lenstool "$EXT/pydeps/lenstool"
cd "$W"

rm -rf glafic2 && cp -r "$EXT/src/glafic2" glafic2 && cd glafic2
make LIBPATH="$D/lib" INCPATH="$D/include" LIBS="-lm $D/lib/libcfitsio.a $D/lib/libfftw3.a -lgsl -lgslcblas -lz" > ../gl_make.log 2>&1
mkdir -p "$EXT/glafic/bin" && cp glafic "$EXT/glafic/bin/" && cp -r manual "$EXT/glafic/"
PYINC="$($PY -c 'import sysconfig; print("-I" + sysconfig.get_paths()["include"])')"
make python LIBPATH="$D/lib" INCPATH="$D/include" PY_INC="$PYINC" PY_LDS="" \
     PY_LIBS="-lm -L$D/lib -lcfitsio -lfftw3 -lgsl -lgslcblas -lz -Wl,-rpath,$D/lib" > ../gl_py.log 2>&1
mkdir -p "$EXT/pydeps/glafic" && cp python/glafic/__init__.py python/glafic/glafic.so "$EXT/pydeps/glafic/"
cd "$W"

$PY -m pip install -q --no-deps --target "$EXT/pydeps" lenstronomy==1.14.3
echo "built: $(ls "$EXT/lenstool/lib/liblenstool.so" "$EXT/pydeps/glafic/glafic.so" "$EXT/pydeps/lenstronomy/__init__.py")"
