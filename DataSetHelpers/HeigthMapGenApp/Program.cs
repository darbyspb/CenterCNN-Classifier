using System;
using System.Drawing;
using System.Globalization;
using System.IO;

class HeightMap
{
    public static void Main(string[] args)
    {
        if (args == null || args.Length == 0)
        {
            Console.WriteLine("Необхідно вказати шлях до папки з CSV.");
            return;
        }
        Console.OutputEncoding = System.Text.Encoding.UTF8;
        Console.InputEncoding = System.Text.Encoding.UTF8;
        string sourceFolder = args[0];
        string outputFolder = args.Length > 1 ? args[1] : Path.Combine(Directory.GetCurrentDirectory(), new DirectoryInfo(sourceFolder).Name + "HM");

        if (!Directory.Exists(outputFolder))
            Directory.CreateDirectory(outputFolder);

        int fileCounter = 0;
        var files = Directory.GetFiles(sourceFolder, "*.csv");
        foreach (string file in files)
        {
            fileCounter++;
            Console.WriteLine($"Working on {fileCounter}/{files.Count()}");
            ConvertCSVToPNG(file, outputFolder);
        }

        Console.WriteLine("Ready.");
    }

    private static void ConvertCSVToPNG(string csvPath, string outputFolder)
    {
        string[] lines = File.ReadAllLines(csvPath);
        int cellSize = 8;
        int width = lines[0].Split(';').Length * cellSize;
        int height = lines.Length * cellSize;

        double maxVal = double.MinValue;
        double minVal = double.MaxValue;

        foreach (string line in lines)
        {
            string[] cells = line.Split(';');
            foreach (string cell in cells)
            {
                if (double.TryParse(cell, NumberStyles.Any, CultureInfo.InvariantCulture, out double val))
                {
                    if (val > maxVal) maxVal = val;
                    if (val < minVal && val != 0) minVal = val; 
                }
            }
        }

        using Bitmap bmp = new Bitmap(width, height);
        for (int y = 0; y < lines.Length; y++)
        {
            string[] cells = lines[y].Split(';');
            for (int x = 0; x < cells.Length; x++)
            {
                if (double.TryParse(cells[x], NumberStyles.Any, CultureInfo.InvariantCulture, out double val))
                {
                    Color color = val == 0 ? Color.White : GetGray(val, minVal, maxVal);
                    
                    for (int dy = 0; dy < cellSize; dy++)
                        for (int dx = 0; dx < cellSize; dx++)
                            bmp.SetPixel(x * cellSize + dx, y * cellSize + dy, color);
                }
            }
        }

        string outputFile = Path.Combine(outputFolder, Path.GetFileNameWithoutExtension(csvPath) + "HM.png");
        bmp.Save(outputFile, System.Drawing.Imaging.ImageFormat.Png);
    }

    private static Color GetGray(double val, double min, double max)
    {
        int intensity = 255 - (int)((val - min) / (max - min) * 255); // "255 -" if 0 height is white 
        //Console.WriteLine(min + " " + max + " " + intensity);
        if (intensity < 0) intensity = 0;
        if (intensity > 255) intensity = 255;
        return Color.FromArgb(intensity, intensity, intensity);
    }
}


