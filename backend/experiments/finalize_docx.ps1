# Mở báo cáo bằng Microsoft Word, cập nhật mục lục / danh mục hình / danh mục bảng / số trang, lưu lại và xuất PDF.
# Dùng: powershell -ExecutionPolicy Bypass -File finalize_docx.ps1 -Docx <đường dẫn .docx> [-Pdf <đường dẫn .pdf>]
param(
    [Parameter(Mandatory = $true)][string]$Docx,
    [string]$Pdf = ""
)
$ErrorActionPreference = "Stop"
$Docx = (Resolve-Path $Docx).Path
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    $doc = $word.Documents.Open($Docx, $false, $false, $false)
    # Hai lượt: lượt 1 điền mục lục (làm số trang dịch chuyển), lượt 2 cập nhật lại số trang
    for ($i = 0; $i -lt 2; $i++) {
        $doc.Fields.Update() | Out-Null
        foreach ($toc in $doc.TablesOfContents) { $toc.Update() | Out-Null }
        foreach ($tof in $doc.TablesOfFigures) { $tof.Update() | Out-Null }
        $doc.Repaginate()
    }
    $doc.Save()
    if ($Pdf -ne "") {
        $doc.ExportAsFixedFormat($Pdf, 17)  # 17 = wdExportFormatPDF
    }
    "Pages: " + $doc.ComputeStatistics(2)
    $doc.Close($false)
}
finally {
    $word.Quit()
    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($word) | Out-Null
}
