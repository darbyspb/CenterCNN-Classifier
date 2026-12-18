using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace DataSetConvertorApp
{
    internal class Program
    {
        static void Main(string[] args)
        {
            string inputDir = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "InputCSV");
            string outputDir = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "OutputCSV");
            int[] targetSizes = { 32, 64, 128 };

            if (!Directory.Exists(inputDir))
            {
                Console.WriteLine("Folder InputCSV not finded!");
                return;
            }

            Directory.CreateDirectory(outputDir);
            var files = Directory.GetFiles(inputDir, "*.csv");
            int ProgressCounter = 0;
            
            foreach (var file in files)
            {
                ProgressCounter++;
                Console.WriteLine($"Progress: {ProgressCounter}/ {files.Length}");
                Console.WriteLine($"Converting: {Path.GetFileName(file)}");
                double[,] originalMatrix = ReadCsv(file);

                foreach (int size in targetSizes)
                {
                    string sizeFolder = Path.Combine(outputDir, $"S{size}");
                    Directory.CreateDirectory(sizeFolder);

                    // Scaling
                    double[,] resized = ResizeMatrix(originalMatrix, size, size);

                    int oldHeight = originalMatrix.GetLength(0);
                    int oldWidth = originalMatrix.GetLength(1);

                    // Rotation
                    for (int i = 0; i < 16; i++)
                    {
                        double angle = i * 22.5;
                        double[,] rotated = RotateMatrix(resized, angle);

                        double angleRad = angle * Math.PI / 180.0;
                        double absCos = Math.Abs(Math.Cos(angleRad));
                        double absSin = Math.Abs(Math.Sin(angleRad));

                        double virtualWidth = (oldWidth * absCos) + (oldHeight * absSin);
                        double virtualHeight = (oldWidth * absSin) + (oldHeight * absCos);

                        string fileName = Path.GetFileNameWithoutExtension(file);
                        string outName = $"{fileName}S{size}R{(int)angle}H{(int)virtualHeight}W{(int)virtualWidth}.csv";

                        WriteCsv(Path.Combine(sizeFolder, outName), rotated);
                    }
                }
            }


        }



        static double[,] ReadCsv(string path)
        {
            var lines = File.ReadAllLines(path);
            int rows = lines.Length;
            int cols = lines[0].Split(';').Length;
            double[,] matrix = new double[rows, cols];

            for (int i = 0; i < rows; i++)
            {
                var values = lines[i].Split(';');
                for (int j = 0; j < cols; j++)
                {
                    double.TryParse(values[j], NumberStyles.Any, CultureInfo.InvariantCulture, out matrix[i, j]);
                }
            }
            return matrix;
        }

        // Bilinear interpolation for resizing (without losing aspect ratio)
        static double[,] ResizeMatrix(double[,] source, int newWidth, int newHeight)
        {
            double[,] result = new double[newHeight, newWidth];
            int oldHeight = source.GetLength(0);
            int oldWidth = source.GetLength(1);

            // Find coeff to write obj without deformation
            double scale = Math.Min((double)newWidth / oldWidth, (double)newHeight / oldHeight);

            // new sizes
            int scaleWidth = (int)(oldWidth * scale);
            int scaleHeight = (int)(oldHeight * scale);

            // Calc offsets for center
            int offsetX = (newWidth - scaleWidth) / 2;
            int offsetY = (newHeight - scaleHeight) / 2;

            // interpolation ratio
            double ratioX = (double)(oldWidth - 1) / (scaleWidth - 1);
            double ratioY = (double)(oldHeight - 1) / (scaleHeight - 1);

            for (int i = 0; i < scaleHeight; i++)
            {
                for (int j = 0; j < scaleWidth; j++)
                {
                    int x = (int)(ratioX * j);
                    int y = (int)(ratioY * i);
                    double xDiff = (ratioX * j) - x;
                    double yDiff = (ratioY * i) - y;

                    double a = source[y, x];
                    double b = source[y, Math.Min(x + 1, oldWidth - 1)];
                    double c = source[Math.Min(y + 1, oldHeight - 1), x];
                    double d = source[Math.Min(y + 1, oldHeight - 1), Math.Min(x + 1, oldWidth - 1)];

                    double val = a * (1 - xDiff) * (1 - yDiff)
                        + b * (xDiff) * (1 - yDiff)
                        + c * (yDiff) * (1 - xDiff)
                        + d * (xDiff * yDiff);

                    int targetY = i + offsetY;
                    int targetX = j + offsetX;

                    if (targetY < newHeight && targetX < newWidth)
                    {
                        result[targetY, targetX] = val;
                    }
                }
            }
            return result;
        }

        //Rotate the matrix around the center
        static double[,] RotateMatrix(double[,] matrix, double angleDegrees)
        {
            int size = matrix.GetLength(0);
            double center = (size - 1) / 2.0;
            double angleRad = angleDegrees * Math.PI / 180.0;
            double cos = Math.Cos(angleRad);
            double sin = Math.Sin(angleRad);

            // collect points
            var points = new List<(int x, int y)>();
            for (int i = 0; i < size; i++)
                for (int j = 0; j < size; j++)
                    if (matrix[i, j] > 0.00001) points.Add((j, i));

            if (points.Count == 0) return new double[size, size];

            // Iterative scaling 
            double adaptiveScale = 1.0;
            bool fits = false;
            while (!fits && adaptiveScale > 0.1)
            {
                fits = true;
                foreach (var p in points)
                {
                    double xRel = (p.x - center) * adaptiveScale;
                    double yRel = (p.y - center) * adaptiveScale;
                    double rotX = xRel * cos - yRel * sin + center;
                    double rotY = xRel * sin + yRel * cos + center;

                    if (rotX < 0 || rotX >= size - 1 || rotY < 0 || rotY >= size - 1)
                    {
                        fits = false;
                        adaptiveScale -= 0.01;
                        break;
                    }
                }
            }
            adaptiveScale -= 0.005; // Additional margin

            // Temporary rotation to calculate new center
            double minRotX = size, maxRotX = 0, minRotY = size, maxRotY = 0;
            foreach (var p in points)
            {
                double xRel = (p.x - center) * adaptiveScale;
                double yRel = (p.y - center) * adaptiveScale;
                double rotX = xRel * cos - yRel * sin + center;
                double rotY = xRel * sin + yRel * cos + center;

                if (rotX < minRotX) minRotX = rotX; if (rotX > maxRotX) maxRotX = rotX;
                if (rotY < minRotY) minRotY = rotY; if (rotY > maxRotY) maxRotY = rotY;
            }

            // calc shiftX for new center
            double currentObjCenterX = (minRotX + maxRotX) / 2.0;
            double currentObjCenterY = (minRotY + maxRotY) / 2.0;
            double shiftX = center - currentObjCenterX;
            double shiftY = center - currentObjCenterY;

            // Final "painting"
            double[,] result = new double[size, size];
            for (int i = 0; i < size; i++)
            {
                for (int j = 0; j < size; j++)
                {
                    double xCentered = (j - center - shiftX) / adaptiveScale;
                    double yCentered = (i - center - shiftY) / adaptiveScale;

                    double oldX = xCentered * cos + yCentered * sin + center;
                    double oldY = -xCentered * sin + yCentered * cos + center;

                    if (oldX >= 0 && oldX < size - 1 && oldY >= 0 && oldY < size - 1)
                    {
                        int x0 = (int)oldX;
                        int y0 = (int)oldY;
                        double dx = oldX - x0;
                        double dy = oldY - y0;

                        result[i, j] = (1 - dx) * (1 - dy) * matrix[y0, x0] +
                                       dx * (1 - dy) * matrix[y0, x0 + 1] +
                                       (1 - dx) * dy * matrix[y0 + 1, x0] +
                                       dx * dy * matrix[y0 + 1, x0 + 1];
                    }
                }
            }
            return result;
        }

        static void WriteCsv(string path, double[,] matrix)
        {
            int rows = matrix.GetLength(0);
            int cols = matrix.GetLength(1);
            using (var sw = new StreamWriter(path))
            {
                for (int i = 0; i < rows; i++)
                {
                    var line = new string[cols];
                    for (int j = 0; j < cols; j++)
                    {
                        
                        line[j] = matrix[i, j].ToString("0.####", CultureInfo.InvariantCulture);
                    }
                    sw.WriteLine(string.Join(";", line));
                }
            }
        }
    }
}
