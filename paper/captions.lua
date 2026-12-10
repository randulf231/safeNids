-- Number table and figure captions in the Word copy ("Table 1.", "Fig. 1."), as IEEEtran does in the PDF.
local t, f = 0, 0

local function prefix(caption, label)
  local blocks = caption.long
  if #blocks > 0 and blocks[1].content then
    table.insert(blocks[1].content, 1, pandoc.Space())
    table.insert(blocks[1].content, 1, pandoc.Strong(pandoc.Str(label)))
  else
    caption.long = { pandoc.Plain({ pandoc.Strong(pandoc.Str(label)) }) }
  end
  return caption
end

function Table(tbl)
  t = t + 1
  tbl.caption = prefix(tbl.caption, "Table " .. t .. ".")
  return tbl
end

function Figure(fig)
  f = f + 1
  fig.caption = prefix(fig.caption, "Fig. " .. f .. ".")
  return fig
end
