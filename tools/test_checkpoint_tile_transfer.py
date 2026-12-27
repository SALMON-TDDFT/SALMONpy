"""Manual synthetic scalar/orbital grid-transfer test, without a SALMON calculation."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

repo = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(
    description="Standalone checkpoint grid-transfer validation; no GS/SCF/MPI startup"
)
parser.add_argument("output", type=Path, help="new build and result directory")
parser.add_argument("--compiler", default="gfortran")
args = parser.parse_args()
root = args.output.expanduser().resolve()
root.mkdir(exist_ok=False)
include = repo / "runtime/sources/solver/src/rt/checkpoint_tile_transfer.inc"
if not include.is_file():
    raise FileNotFoundError("shared checkpoint tile transfer implementation missing")
text='''module tile_fixture
 implicit none
 type s_scalar
 real(8),allocatable::f(:,:,:)
 end type
 type s_vector
 real(8),allocatable::v(:,:,:,:)
 end type
 type s_orbital
 real(8),allocatable::rwf(:,:,:,:,:,:,:)
 complex(8),allocatable::zwf(:,:,:,:,:,:,:)
 logical::update_zwf_overlap=.false.
 end type
 type s_poisson
 integer::iterVh=0
 complex(8),allocatable::zrhoG_ele(:,:,:),ff1x(:,:,:)
 end type
 type s_rgrid
 integer::is(3),ie(3),is_array(3),ie_array(3),num(3)
 end type
 contains
 include 'checkpoint_tile_transfer.inc'
end module
program test_tiles
 use tile_fixture
 implicit none
 type(s_poisson)::old_poisson,fresh_poisson,restored_poisson,density_target,density_source
 type(s_vector)::vector,source_vector
 type(s_scalar)::scalar,source_scalar
 type(s_scalar),allocatable::history(:,:),source_history(:,:),channels(:),source_channels(:)
 type(s_orbital)::target,source
 type(s_rgrid)::mg
 complex(8),allocatable::columns(:,:,:),piece(:,:,:),column_backup(:,:,:)
 integer::col,column_tile(4),row
 integer::direction,part,i,j,k,status,lo(3),hi(3),g(3),tile(4),mode,destination
 integer::boxes(5,2,4),used,tlo(5),thi(5),blo(5),bhi(5)
 integer(8)::filled
 real(8)::expected
 logical::first
 tile=[1,2,1,1]
 do direction=1,3
 do destination=0,2
 do mode=0,1
 mg%is=1;mg%ie=4
 if(destination>0)then
  mg%is(direction)=1+2*(destination-1)
  mg%ie(direction)=2*destination
 endif
 mg%is_array=mg%is-2;mg%ie_array=mg%ie+2;mg%num=mg%ie-mg%is+1
 column_tile=tile
 if(destination>0)column_tile=[destination,destination,1,1]
 first=.true.;status=0
 allocate(density_target%zrhoG_ele(mg%is(1):mg%ie(1),mg%is(2):mg%ie(2),mg%is(3):mg%ie(3)))
 density_target%zrhoG_ele=99d0
 allocate(source_history(-1:1,2:3),source_channels(0:1))
 do part=1,2
 lo=1;hi=4;lo(direction)=2*part-1;hi(direction)=2*part
 allocate(source%rwf(lo(1):hi(1),lo(2):hi(2),lo(3):hi(3),1:1,1:2,1:1,1:1))
 allocate(source%zwf(lo(1):hi(1),lo(2):hi(2),lo(3):hi(3),1:1,1:2,1:1,1:1))
 allocate(source_scalar%f(lo(1):hi(1),lo(2):hi(2),lo(3):hi(3)))
 allocate(source_vector%v(1:3,lo(1):hi(1),lo(2):hi(2),lo(3):hi(3)))
 allocate(density_source%zrhoG_ele(lo(1):hi(1),lo(2):hi(2),lo(3):hi(3)))
 do k=lo(3),hi(3)
 do j=lo(2),hi(2)
 do i=lo(1),hi(1)
 expected=real(100*i+10*j+k,8)
 source%rwf(i,j,k,1,:,1,1)=[expected,-expected]
 source%zwf(i,j,k,1,:,1,1)=[cmplx(expected,-expected,8),cmplx(-expected,expected,8)]
 source_scalar%f(i,j,k)=expected
 source_vector%v(:,i,j,k)=[expected,-expected,2d0*expected]
 density_source%zrhoG_ele(i,j,k)=cmplx(expected,-expected,8)
 enddo
 enddo
 enddo
 source_history(-1,2)=source_scalar
 source_history(0,2)=source_scalar
 source_history(1,2)=source_scalar
 source_history(-1,3)=source_scalar
 source_history(0,3)=source_scalar
 source_history(1,3)=source_scalar
 source_channels(0)=source_scalar
 source_channels(1)=source_scalar
 do col=1,2
 allocate(piece(product(hi-lo+1),1,1))
 piece(:,1,1)=reshape(source%zwf(:,:,:,1,col,1,1),[product(hi-lo+1)])
 call checkpoint_merge_columns(columns,piece,first.and.col==1,lo,hi,mg,[col,col,1,1],column_tile,status)
 deallocate(piece)
 enddo
 call checkpoint_merge_poisson_density(density_target,density_source,first,[4,4,4],status)
 call checkpoint_merge_scalar_channels(channels,source_channels,first,lo,hi,mg,status)
 call checkpoint_merge_scalar_history(history,source_history,first,lo,hi,mg,status)
 call checkpoint_merge_scalar(scalar,source_scalar,first,lo,hi,mg,status)
 call checkpoint_merge_vector(vector,source_vector,first,lo,hi,mg,status)
 if(mode==1)then
  call checkpoint_merge_orbital(target,source,first,lo,hi,mg,[4,4,4],status,tile,periodic=.true.)
 else
  call checkpoint_merge_orbital(target,source,first,lo,hi,mg,[4,4,4],status,tile)
 endif
 if(status/=0)stop 1
 first=.false.
 deallocate(source%rwf,source%zwf,source_scalar%f,source_vector%v,density_source%zrhoG_ele)
 enddo
 do k=mg%is_array(3),mg%ie_array(3)
 do j=mg%is_array(2),mg%ie_array(2)
 do i=mg%is_array(1),mg%ie_array(1)
 g=[i,j,k]
 if(mode==1)g=modulo(g-1,4)+1
 expected=0d0
 if(all(g>=1).and.all(g<=4))expected=real(100*g(1)+10*g(2)+g(3),8)
 if(any(target%rwf(i,j,k,1,:,1,1)/=[expected,-expected]))stop 2
 if(any(target%zwf(i,j,k,1,:,1,1)/=[cmplx(expected,-expected,8),cmplx(-expected,expected,8)]))stop 3
 enddo
 enddo
 enddo
 do k=mg%is(3),mg%ie(3)
 do j=mg%is(2),mg%ie(2)
 do i=mg%is(1),mg%ie(1)
 row=1+i-mg%is(1)+mg%num(1)*((j-mg%is(2))+mg%num(2)*(k-mg%is(3)))
 do col=column_tile(1),column_tile(2)
 expected=real(100*i+10*j+k,8)
 if(col==2)expected=-expected
 if(columns(row,col-column_tile(1)+1,1)/=cmplx(expected,-expected,8))stop 31
 enddo
 if(scalar%f(i,j,k)/=real(100*i+10*j+k,8))stop 4
 expected=real(100*i+10*j+k,8)
 if(any(vector%v(:,i,j,k)/=[expected,-expected,2d0*expected]))stop 30
 if(density_target%zrhoG_ele(i,j,k)/=cmplx(expected,-expected,8))stop 28
 enddo
 enddo
 enddo
 if(any(lbound(history)/=[-1,2]).or.any(ubound(history)/=[1,3]))stop 5
 if(any(lbound(channels)/=[0]).or.any(ubound(channels)/=[1]))stop 6
 do k=2,3
 do j=-1,1
 if(any(history(j,k)%f/=scalar%f))stop 7
 enddo
 enddo
 do j=0,1
 if(any(channels(j)%f/=scalar%f))stop 8
 enddo
 ! Donor history shape changes must be rejected before target mutation.
 deallocate(source_history)
 allocate(source_history(0:1,2:3))
 status=0
 call checkpoint_merge_scalar_history(history,source_history,.false.,lo,hi,mg,status)
 if(status/=11)stop 9
 if(any(history(-1,2)%f/=scalar%f))stop 10
 deallocate(source_channels)
 allocate(source_channels(1:2))
 status=0
 call checkpoint_merge_scalar_channels(channels,source_channels,.false.,lo,hi,mg,status)
 if(status/=11)stop 11
 if(any(channels(0)%f/=scalar%f))stop 12
 ! An absent optional family removes a stale target on the first donor.
 deallocate(source_history,source_channels)
 status=0
 call checkpoint_merge_scalar_history(history,source_history,.true.,lo,hi,mg,status)
 call checkpoint_merge_scalar_channels(channels,source_channels,.true.,lo,hi,mg,status)
 if(status/=0.or.allocated(history).or.allocated(channels))stop 13
 column_backup=columns
 allocate(piece(product(hi-lo+1)+1,1,1));piece=0d0
 status=0
 call checkpoint_merge_columns(columns,piece,.false.,lo,hi,mg,[1,1,1,1],column_tile,status)
 if(status/=11.or.any(columns/=column_backup))stop 32
 deallocate(piece)
 allocate(piece(0:product(hi-lo+1)-1,1:1,1:1));piece=0d0
 status=0
 call checkpoint_merge_columns(columns,piece,.false.,lo,hi,mg,[1,1,1,1],column_tile,status)
 if(status/=11.or.any(columns/=column_backup))stop 33
 deallocate(piece,columns,column_backup)
 deallocate(target%rwf,target%zwf,scalar%f,vector%v,density_target%zrhoG_ele)
 enddo
 enddo
 enddo
 ! Compressed rectangular coverage: split spatial/orbital boxes cover the tile.
 tlo=[1,1,1,1,1];thi=[4,4,4,2,1]
 used=0;filled=0_8;status=0
 do i=1,2
 do j=1,2
 blo=tlo;bhi=thi
 blo(1)=2*i-1;bhi(1)=2*i
 blo(4)=j;bhi(4)=j
 call checkpoint_cover_tile(boxes,used,filled,blo,bhi,tlo,thi,status)
 enddo
 enddo
 if(status/=0.or.used/=4)stop 14
 if(.not.checkpoint_cover_complete(filled,tlo,thi))stop 15
 ! A duplicate must leave the coverage record untouched.
 call checkpoint_cover_tile(boxes,used,filled,blo,bhi,tlo,thi,status)
 if(status/=11.or.used/=4.or.filled/=128_8)stop 16
 ! Missing tiles must not pass merely because their orbital/k ranges match.
 if(checkpoint_cover_complete(64_8,tlo,thi))stop 17
 ! A donor outside the target contributes nothing and requires no slot.
 status=0;blo=thi+1;bhi=thi+2
 call checkpoint_cover_tile(boxes,used,filled,blo,bhi,tlo,thi,status)
 if(status/=0.or.used/=4.or.filled/=128_8)stop 18
 ! Keep the new layout's scratch; preserve saved reciprocal density for energy.
 old_poisson%iterVh=7;fresh_poisson%iterVh=0
 allocate(old_poisson%zrhoG_ele(1:2,1:2,1:2),fresh_poisson%zrhoG_ele(1:2,1:2,1:2))
 allocate(old_poisson%ff1x(1:4,1:2,1:2),fresh_poisson%ff1x(-1:1,1:2,1:2))
 old_poisson%zrhoG_ele=(2d0,-3d0);fresh_poisson%zrhoG_ele=0d0
 old_poisson%ff1x=99d0;fresh_poisson%ff1x=11d0
 status=0
 call checkpoint_restore_poisson_layout(restored_poisson,old_poisson,fresh_poisson,status)
 if(status/=0.or.restored_poisson%iterVh/=7)stop 19
 if(any(lbound(restored_poisson%ff1x)/=[-1,1,1]))stop 20
 if(any(restored_poisson%ff1x/=11d0))stop 21
 if(any(restored_poisson%zrhoG_ele/=old_poisson%zrhoG_ele))stop 22
 if(any(fresh_poisson%zrhoG_ele/=0d0).or.any(old_poisson%ff1x/=99d0))stop 23
 ! Until reciprocal-grid remapping exists, reject mismatched density layout.
 deallocate(old_poisson%zrhoG_ele)
 allocate(old_poisson%zrhoG_ele(2:3,1:2,1:2))
 call checkpoint_restore_poisson_layout(restored_poisson,old_poisson,fresh_poisson,status)
 if(status/=11)stop 24
 status=0
 call checkpoint_merge_poisson_density(restored_poisson,old_poisson,.true.,[2,2,2],status)
 if(status/=11)stop 29
 if(any(restored_poisson%ff1x/=11d0))stop 25
 if(any(restored_poisson%zrhoG_ele/=(2d0,-3d0)))stop 26
 if(checkpoint_cover_complete(0_8,[1,1,1],[huge(0),huge(0),huge(0)]))stop 27
 print *,'checkpoint tile transfer PASS: isolated/periodic, x/y/z, full/partitioned, real/complex'
end program
'''
(root / "test.f90").write_text(text, encoding='utf-8')
(root / "checkpoint_tile_transfer.inc").write_bytes(include.read_bytes())
checker = repo / "tools/check_forbidden_eigensolvers.py"


def run(command):
    subprocess.run(command, cwd=root, check=True)


run([sys.executable, str(checker), "--source-root", str(repo / "runtime/sources/solver/src")])
run([sys.executable, str(checker), "--source-root", str(root)])
run([
    args.compiler,
    "-O0",
    "-g",
    "-fcheck=all",
    "-ffpe-trap=invalid,zero,overflow",
    "-ffree-line-length-none",
    "-c",
    "test.f90",
    "-o",
    "test.o",
])
run([sys.executable, str(checker), "--object-tree", str(root)])
run([args.compiler, "test.o", "-o", "test_tiles"])
run([str(root / "test_tiles")])
record = {
    "passed": True,
    "cases": 18,
    "scalar_channels_and_history": True,
    "dense_grid_rows_and_columns": True,
    "malformed_column_shape_and_bounds_rejected": True,
    "rectangular_coverage_overlap_and_holes": True,
    "poisson_new_scratch_and_saved_reciprocal_density": True,
    "periodic_reciprocal_density_tile_transfer": True,
    "changed_family_bounds_rejected": True,
    "absent_optional_family_cleared": True,
    "binary_sha256": hashlib.sha256((root / "test_tiles").read_bytes()).hexdigest(),
    "ieee_array_inquiries_added": False,
}
(root / "checks.json").write_text(json.dumps(record, indent=2) + "\n", encoding='utf-8')
