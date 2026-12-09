! The statements with which STELLOPT reads a coils file of MAKEGRID, in a program
! that prints what they read. It is the reference of section 15.2 of
! docs/validation.md, and validation/stellopt_coils_reader.py compiles and runs it.
!
! The statements are those of LIBSTELL/Sources/Modules/biotsavart.f of STELLOPT
! (https://github.com/PrincetonUniversity/STELLOPT) at its commit
! 8f292717e0eb54c5f9c605bbf797b5e5dd8de141, in the order of that file and in free
! form, and each block names the lines it copies. The kind of the real numbers is
! that of LIBSTELL/Sources/Modules/stel_kinds.f. Left out is what does not decide
! what is read: the lower-case copy of a line, which the file makes and does not
! use, its messages, its first pass, which counts the groups and the largest number
! of points of a coil, and the building of the coils and of their groups. Where the
! file builds a coil this program prints it, the points are held in an array of a
! fixed size, and `icoil` numbers the coils of the file where the file numbers
! those of a group.
!
! STELLOPT is under the MIT licence, which validation/data/README.md has in full:
! Copyright (c) 2020, Princeton Plasma Physics Laboratory and STELLOPT developers.

program stellopt_coils_reader
   implicit none

   ! stel_kinds.f, line 7.
   integer, parameter :: rprec = selected_real_kind(15, 300)
   ! biotsavart.f, lines 100, 105 and 107 to 110.
   integer, parameter :: iou_coil0 = 22
   integer :: istat, i_line
   integer :: iou_coil
   integer :: n_line_start_string, n_line_skip
   character(len=200) :: line, group
   character(len=28) :: start_string = '** coils_dot_starts_below **'
   ! biotsavart.f, lines 359, 361, 362, 365 and 368. The file sizes `xnod_in` by its
   ! first pass.
   integer, parameter :: nmaxnodes = 5000
   integer :: i, igroup, inodes, nnod, icoil
   real(rprec), dimension(3, nmaxnodes) :: xnod_in
   real(rprec) :: currin, currin_first
   character(len=100) :: group_id
   logical :: lparsed
   ! Of this program alone: the name of the file, and the number of field periods,
   ! which the file keeps in its module.
   character(len=1000) :: coil_file
   integer :: nfp_bs

   call get_command_argument(1, coil_file)
   iou_coil = iou_coil0
   open (unit=iou_coil, file=trim(coil_file), status='old', form='formatted', iostat=istat)
   if (istat .ne. 0) stop 'Error opening input coil file'

   ! biotsavart.f, lines 125 to 157: the line of the start string, if there is one.
   i_line = 0
   n_line_start_string = 0
   read_loop: do
      i_line = i_line + 1
      read (iou_coil, '(a)', end=100, iostat=istat) line
      if (istat .ne. 0) then
         write (6, *) 'Problem in parse_coils_file. istat =', istat
         stop
      end if
      istat = index(line, start_string)
      if (istat .eq. 0) then
         cycle
      else
         n_line_start_string = i_line
         exit
      end if
   end do read_loop

100 if (n_line_start_string .eq. 0) then
      rewind (iou_coil, iostat=istat)
      if (istat .ne. 0) then
         write (6, *) 'Problem 2 in parse_coils_file. istat =', istat
         stop
      end if
   end if
   n_line_skip = 3 + n_line_start_string

   ! biotsavart.f, lines 160 to 164: the number of field periods.
   read (iou_coil, '(a)', iostat=istat) line
   istat = index(line, 'periods')
   if (istat .eq. 0) stop 'First line of coils file must contain # periods'
   read (line, *, iostat=istat) group, nfp_bs
   write (6, '(a,i0)') 'periods ', nfp_bs

   ! biotsavart.f, lines 396 to 405: the lines that are not read.
   rewind (iou_coil, iostat=istat)
   do i = 1, n_line_skip
      read (iou_coil, '(a)') line
   end do
   inodes = 0
   icoil = 0

   ! biotsavart.f, lines 409 to 484: the coils. Where the file builds a coil of
   ! `nnod` points with the current `currin_first`, this program prints it.
   coil_loop: do
      read (iou_coil, '(a)', end=200) line
      if (line(1:3) .eq. 'end') exit
      inodes = inodes + 1

      read (line, *, iostat=istat) xnod_in(1:3, inodes), currin

      if (inodes .eq. 1) currin_first = currin

      read (line, *, iostat=istat) xnod_in(1:3, inodes), currin, igroup, group_id
      lparsed = (istat .eq. 0)
      if (lparsed) then
         icoil = icoil + 1
         select case (inodes)
         case (1)
            write (6, '(a,i0,a)') 'coil ', icoil, ' is a circular coil'
         case (2)
            write (6, '(a,i0,a)') 'coil ', icoil, ' is a two point filament'
         case default
            nnod = inodes - 1
            write (6, '(a,i0,a,i0,a,es24.16e3,a,i0,a,a,a)') 'coil ', icoil, ' points ', nnod, &
               ' current ', currin_first, ' group ', igroup, ' name [', trim(group_id), ']'
            do i = 1, nnod
               write (6, '(3es25.16e3)') xnod_in(1:3, i)
            end do
         end select
         inodes = 0
      end if
   end do coil_loop

   write (6, '(a,i0)') 'end, lines of no coil ', inodes
   stop

200 write (6, '(a,i0)') 'end of file, lines of no coil ', inodes

end program stellopt_coils_reader
