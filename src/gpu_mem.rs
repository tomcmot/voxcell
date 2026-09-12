
use std::marker::PhantomData;

use anyhow::{anyhow, Result};
use sdl3::gpu::{Buffer, BufferRegion, BufferUsageFlags, CopyPass, Device, TransferBufferLocation, TransferBufferUsage};

struct Slot {
    offset: u32,
    size: u32,
}

struct Page {
    buffer: Buffer,
    size: u32,
    free_list: Vec<Slot>
}

impl Page {
    pub fn new<T>(device: &Device, size: u32) -> Result<Page> {
        let buffer = device.create_buffer()
            .with_size(size * size_of::<T>() as u32)
            .with_usage(BufferUsageFlags::VERTEX)
            .build()?;

        Ok(Page {
                    buffer,
                    size,
                    free_list: vec![
                        Slot {
                            offset: 0,
                            size
                        }
                    ]
                }
            )
    }
}
// used for chunk data, T is vertex data (kept generic here so I don't need to import Vertex)
pub struct Arena<T> {
    pages: Vec<Page>,
    page_size: u32,
    _marker: PhantomData<T>
}

// Slot + what Page
pub struct Handle {
    page: usize,
    pub offset: u32,
    size: u32,
    pub entries: u32,
}

impl <T> Arena<T> {
    pub fn new(device: &Device, size: u32) -> Result<Self> {
        let page = Page::new::<T>(device, size)?;
        Ok(Arena {
            pages: vec![page
            ],
            page_size: size,
            _marker: PhantomData
        })
    }

    pub fn allocate(&mut self, device: &Device, size: u32) -> Result<Handle> {
        let mut page_slot = None;
        for (p_i, page) in self.pages.iter().enumerate() {
            for (s_i, slot) in page.free_list.iter().enumerate() {
                if slot.size >= size {
                    page_slot = Some((p_i, s_i))
                }
            }
        }
        let (p,s) = 
            match page_slot {
                Some(v) => v,
                None => {
                    let page = Page::new::<T>(device, self.page_size)?;
                    let i = self.pages.len();
                    self.pages.push(page);
                    (i, 0)
                },
        };
        let slot = self.pages[p].free_list.swap_remove(s);
        let new_slot = Slot {
            offset: slot.offset,
            size: slot.size.min(size + size / 4)
        };
        let remaining = Slot {
            offset: slot.offset + new_slot.size,
            size: slot.size - new_slot.size
        };
        self.pages[p].free_list.push(remaining);
        self.pages[p].free_list.sort_by_key(|f| f.offset);
        Ok(Handle {
            page: p,
            offset: new_slot.offset,
            size: new_slot.size,
            entries: 0,
        })
    }

    pub fn upload(&mut self, device: &Device, copy_pass: &CopyPass, handle: &mut Handle, data: &[T]) -> Result<()> 
        where T: Copy, {
        if data.len() as u32 > handle.size {
            return Err(anyhow!("Cannot upload more than size"))
        }
        let size = (size_of::<T>() * data.len()) as u32;
        let transfer_buffer = device
            .create_transfer_buffer()
            .with_size(size)
            .with_usage(TransferBufferUsage::UPLOAD)
            .build()?;
        let mut mem = transfer_buffer.map(device, false);
        mem.mem_mut().copy_from_slice(data);
        mem.unmap();
        let location = TransferBufferLocation::default()
            .with_offset(0)
            .with_transfer_buffer(&transfer_buffer);
        let region = BufferRegion::default()
            .with_buffer(&self.pages[handle.page].buffer)
            .with_offset(handle.offset * size_of::<T>() as u32)
            .with_size(size);
        copy_pass.upload_to_gpu_buffer(location, region, false);
        handle.entries = data.len() as u32;
        Ok(())
    }

    pub fn get_buffer(&self, handle: &Handle) -> &Buffer {
        &self.pages[handle.page].buffer
    }

    pub fn free(&mut self, handle: Handle) {
        self.pages[handle.page].free_list.push(Slot { offset: handle.offset, size: handle.size});
        self.pages[handle.page].free_list.sort_by_key(|f| f.offset);
        self.pages[handle.page].free_list.dedup_by(|a, b|  { 
            if a.offset + a.size == b.offset {
                a.size = a.size + b.size;
                true
            } else {
                false
            }
         });
    }
}

// used for static buffers
pub fn upload_data<T>(
    device: &Device,
    copy_pass: &CopyPass,
    buffer: &sdl3::gpu::Buffer,
    data: &[T],
) -> Result<()>
where
    T: Copy,
{
    let size = (size_of::<T>() * data.len()) as u32;
    let transfer_buffer = device
        .create_transfer_buffer()
        .with_size(size)
        .with_usage(TransferBufferUsage::UPLOAD)
        .build()?;
    let mut mem = transfer_buffer.map(device, false);
    mem.mem_mut().copy_from_slice(data);
    mem.unmap();
    let location = TransferBufferLocation::default()
        .with_offset(0)
        .with_transfer_buffer(&transfer_buffer);
    let region = BufferRegion::default()
        .with_buffer(buffer)
        .with_offset(0)
        .with_size(size);
    copy_pass.upload_to_gpu_buffer(location, region, false);
    Ok(())
}