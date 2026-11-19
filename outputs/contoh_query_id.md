# 10 contoh query Indonesia (teks ID -> gambar), split TRAIN

Galeri = 2072 gambar train. Train R@1=0.068, R@5=0.171 (lebih rendah dari val karena galeri train jauh lebih besar).

Contoh dipilih untuk MEWAKILI rentang perilaku (berhasil / nyaris / gagal), acak dalam tiap kelompok dengan seed tetap -- bukan memilih hanya yang berhasil, bukan pula hanya yang gagal. Diambil dari train untuk menghindari leakage ke val. '*' pada montase = posisi gambar GT.

| # | Kategori | Query (ID) | Hasil teratas (top-3, nama file) | Benar? | Peringkat GT |
|---|----------|------------|----------------------------------|--------|-------------|
| 1 | berhasil | lampion digantung di depan rumah, stiker keberuntungan ditempel di kaca dan pint | svl_147562659.jpg, svl_146653236.jpg, svl_144425416.jpg | ya | 1 |
| 2 | berhasil | Suasana upacara bendera di salah satu SMA di Indonesia | svl_147525704.jpg, svl_142113372.jpg, svl_140084665.jpg | ya | 1 |
| 3 | berhasil | Foto presiden pertama Indonesia, Ir. Soekarno naik sepeda ontel | svl_143496773.jpg, svl_142644576.jpg, svl_147525836.jpg | ya | 1 |
| 4 | nyaris | cincin dengan mutiara dari lombok | svl_147525899.jpg, svl_147562972.jpg, svl_143131931.jpg | TIDAK | 2 |
| 5 | nyaris | foto di puncak gunung bromo | svl_147563374.jpg, svl_140084005.jpg, svl_140084495.jpg | TIDAK | 2 |
| 6 | nyaris | Es teler segar dengan cincau lembut, potongan buah tropis, dan kuah sirup manis | svl_147525798.jpg, svl_144425435.jpg, svl_147563459.jpg | TIDAK | 5 |
| 7 | gagal | Ini adalah tolak angin, minuman herbal dari Indonesia untuk mengobati masuk angi | svl_142644534.jpg, svl_142113177.jpg, svl_143496698.jpg | TIDAK | 126 |
| 8 | gagal | Pemeran karakter Krisna dalam sebuah sendratari. | svl_144424941.jpg, svl_147562929.jpg, svl_141004342.jpg | TIDAK | 175 |
| 9 | gagal | Soto tangkar ini merupakan soto khas betawi Jakarta | svl_142644576.jpg, svl_141004132.jpg, svl_147562460.jpg | TIDAK | 627 |
| 10 | gagal | Gerobak Jamu | svl_140084673.jpg, svl_140084699.jpg, svl_140084706.jpg | TIDAK | 872 |
